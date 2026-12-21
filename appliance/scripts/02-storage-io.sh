#!/usr/bin/env bash
# 02-storage-io.sh: Configure NVMe storage & Linux kernel I/O tuning for 3-tier
# MoE inference (O_DIRECT + io_uring + pinned staging buffers).
#
# Default mode is NON-DESTRUCTIVE:
#   --storage-mode btrfs-nocow   Applies `chattr +C /models` (Omarchy default btrfs)
#
# Destructive dedicated filesystem / RAID0 requires explicit opt-in flags:
#   --storage-mode dedicated-fs --device /dev/nvme1n1 --fs xfs --confirm-format
#   --storage-mode dedicated-fs --raid0-devices /dev/nvme1n1,/dev/nvme2n1 --fs xfs --confirm-format

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

LOG_TAG="02-storage-io"
STORAGE_MODE="btrfs-nocow"
FS_TYPE="xfs"
TARGET_DEVICE=""
RAID0_DEVICES=""
RAID_MD_DEV="/dev/md/emoe-models"
RAID_CHUNK_KB=512
CONFIRM_FORMAT=0
HUGEPAGES_2M=0

usage() {
    cat <<'EOF'
Usage: 02-storage-io.sh [OPTIONS]

Configures model storage and Linux I/O tuning:
  - btrfs-nocow (default, non-destructive): mkdir -p /models && chattr +C /models
  - dedicated-fs (destructive, opt-in): XFS or ext4 (noatime, data=ordered) or dual-NVMe mdadm RAID0
  - udev rule setting NVMe scheduler=none, rq_affinity=2
  - /etc/security/limits.d/99-emoe-limits.conf (memlock unlimited, nofile 1048576)
  - /etc/sysctl.d/99-emoe-inference.conf (io_uring, swappiness, hugepages, vm tuning)
  - CPU scaling governor -> performance

Options:
  --storage-mode <mode>     btrfs-nocow (default) | dedicated-fs
  --models-dir <path>       Model directory / mount point (default: /models)
  --fs <type>               Filesystem for dedicated-fs: xfs (default) | ext4
  --device <dev>            Single block device for dedicated-fs (e.g. /dev/nvme1n1)
  --raid0-devices <a,b>     Comma-separated NVMe devices for mdadm RAID0 striping
  --raid-dev <dev>          RAID0 array path (default: /dev/md/emoe-models)
  --chunk-kb <KB>           RAID0 chunk / XFS stripe unit in KiB (default: 512)
  --hugepages <count>       2 MiB hugepages count (default: 0; opt-in e.g. 2048 = 4 GiB)
  --confirm-format          Required safety gate for dedicated-fs formatting/RAID0
  --dry-run                 Preview commands only (never formats or writes files)
  -y, --yes                 Non-interactive confirmation (still requires --confirm-format)
  -h, --help                Show this help message
EOF
}

parse_common_flags "$@"
if [[ "${SHOW_HELP}" -eq 1 ]]; then
    usage
    exit 0
fi

set -- "${REMAINING_ARGS[@]}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --storage-mode)
            [[ $# -ge 2 ]] || die "--storage-mode requires btrfs-nocow or dedicated-fs"
            STORAGE_MODE="$2"
            shift 2
            ;;
        --models-dir)
            [[ $# -ge 2 ]] || die "--models-dir requires a path"
            MODELS_DIR="$2"
            shift 2
            ;;
        --fs)
            [[ $# -ge 2 ]] || die "--fs requires xfs or ext4"
            FS_TYPE="$2"
            shift 2
            ;;
        --device)
            [[ $# -ge 2 ]] || die "--device requires a block device path"
            TARGET_DEVICE="$2"
            shift 2
            ;;
        --raid0-devices)
            [[ $# -ge 2 ]] || die "--raid0-devices requires comma-separated devices"
            RAID0_DEVICES="$2"
            shift 2
            ;;
        --raid-dev)
            [[ $# -ge 2 ]] || die "--raid-dev requires a /dev/md* path"
            RAID_MD_DEV="$2"
            shift 2
            ;;
        --chunk-kb)
            [[ $# -ge 2 ]] || die "--chunk-kb requires a KiB value"
            RAID_CHUNK_KB="$2"
            validate_uint "chunk-kb" "${RAID_CHUNK_KB}" 64 4096
            shift 2
            ;;
        --hugepages)
            [[ $# -ge 2 ]] || die "--hugepages requires a count"
            HUGEPAGES_2M="$2"
            validate_uint "hugepages" "${HUGEPAGES_2M}" 0 65536
            shift 2
            ;;
        --confirm-format)
            CONFIRM_FORMAT=1
            shift
            ;;
        *)
            die "Unknown option: $1 (run with --help)"
            ;;
    esac
done

case "${STORAGE_MODE}" in
    btrfs-nocow|dedicated-fs) ;;
    *) die "Invalid --storage-mode '${STORAGE_MODE}': choose btrfs-nocow or dedicated-fs." ;;
esac

case "${FS_TYPE}" in
    xfs|ext4) ;;
    *) die "Invalid --fs '${FS_TYPE}': choose xfs or ext4." ;;
esac

configure_btrfs_nocow() {
    ensure_dir "${MODELS_DIR}" 0755
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] inspect filesystem of ${MODELS_DIR} via findmnt (skip chattr +C if not btrfs or empty)"
        log_info "[DRY-RUN] if btrfs: check compression via 'btrfs property get ${MODELS_DIR} compression' and existing files via lsattr"
        log_info "[DRY-RUN] if btrfs: run 'chattr +C ${MODELS_DIR}' and verify via 'lsattr -d ${MODELS_DIR}'"
        return 0
    fi
    local fs_type=""
    if have_cmd findmnt; then
        fs_type="$(findmnt -no FSTYPE --target "${MODELS_DIR}" 2>/dev/null || true)"
    fi
    if [[ -z "${fs_type}" ]]; then
        log_warn "Could not determine filesystem type for ${MODELS_DIR}; refusing to run chattr +C blindly."
        return 0
    fi
    if [[ "${fs_type}" == "btrfs" ]]; then
        if have_cmd btrfs; then
            local comp=""
            comp="$(btrfs property get "${MODELS_DIR}" compression 2>/dev/null || true)"
            if [[ -n "${comp}" && "${comp}" != *"none"* && "${comp}" == *"compression="* ]]; then
                log_warn "btrfs compression is enabled on ${MODELS_DIR} (${comp})! Compression degrades/breaks O_DIRECT efficiency; disable with 'btrfs property set ${MODELS_DIR} compression none' or use dedicated XFS."
            fi
        fi
        if [[ -n "$(ls -A "${MODELS_DIR}" 2>/dev/null || true)" ]]; then
            log_warn "${MODELS_DIR} is non-empty; chattr +C applies only to NEW files created afterward."
            if have_cmd lsattr; then
                local existing_sample=""
                existing_sample="$(lsattr "${MODELS_DIR}" 2>/dev/null | head -n 5 || true)"
                if [[ -n "${existing_sample}" ]]; then
                    log_info "Sample existing file attributes in ${MODELS_DIR}:\n${existing_sample}"
                fi
            fi
        fi
        run_cmd chattr +C "${MODELS_DIR}"
        if have_cmd lsattr; then
            local dir_attr=""
            dir_attr="$(lsattr -d "${MODELS_DIR}" 2>/dev/null | awk '{print $1}' || true)"
            if [[ "${dir_attr}" == *C* ]]; then
                log_ok "Verified btrfs No_COW (+C) on ${MODELS_DIR} (${dir_attr})."
            else
                log_warn "Expected 'C' attribute on ${MODELS_DIR}, got '${dir_attr:-unknown}'."
            fi
        else
            log_ok "Enabled btrfs No_COW (chattr +C) on ${MODELS_DIR} for optimal O_DIRECT performance."
        fi
    else
        log_info "${MODELS_DIR} is on '${fs_type}' (not btrfs); skipping chattr +C."
    fi
}

assert_device_safe_to_format() {
    local dev="$1"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] WOULD verify ${dev} is a block device, unmounted, and not backing /, /boot, /boot/efi, /home, /var, or swap"
        return 0
    fi
    [[ -b "${dev}" ]] || die "Target '${dev}' is not a valid block device."

    # Check device and all descendants (partitions, dm/crypt, LVM, md) via lsblk.
    if have_cmd lsblk; then
        local mounts=""
        mounts="$(lsblk -rn -o MOUNTPOINTS "${dev}" 2>/dev/null || lsblk -rn -o MOUNTPOINT "${dev}" 2>/dev/null || true)"
        if printf '%s\n' "${mounts}" | grep -qE '\S'; then
            die "Refusing destructive operation on ${dev}: device or child partition is mounted/active (${mounts//$'\n'/ })."
        fi
        local types=""
        types="$(lsblk -rn -o TYPE "${dev}" 2>/dev/null || true)"
        if printf '%s\n' "${types}" | grep -qE '^(crypt|lvm)$'; then
            die "Refusing destructive operation on ${dev}: device hosts crypt/LVM volume(s)."
        fi
    else
        die "lsblk is required to verify ${dev} is unmounted and not a boot/OS disk."
    fi

    if have_cmd findmnt; then
        local fm=""
        fm="$(findmnt -rn -S "${dev}" -o TARGET 2>/dev/null || true)"
        if [[ -n "${fm}" ]]; then
            die "Refusing destructive operation on ${dev}: mounted at ${fm}."
        fi
    fi

    if [[ -r /proc/swaps ]] && grep -qF "${dev}" /proc/swaps; then
        die "Refusing destructive operation on ${dev}: appears active in /proc/swaps."
    fi
}

persist_mdadm_conf() {
    local md_dev="$1"
    local line uuid
    line="$(mdadm --detail --brief "${md_dev}" 2>/dev/null || true)"
    if [[ -z "${line}" ]]; then
        log_warn "mdadm --detail --brief ${md_dev} returned empty output; inspect /etc/mdadm.conf manually."
        return 0
    fi
    uuid="$(printf '%s\n' "${line}" | sed -nE 's/.*UUID=([^[:space:]]+).*/\1/p' | head -n 1 || true)"
    if [[ -n "${uuid}" && -f /etc/mdadm.conf ]] && grep -qF "UUID=${uuid}" /etc/mdadm.conf 2>/dev/null; then
        log_info "/etc/mdadm.conf already contains array UUID=${uuid}; skipping duplicate append."
        return 0
    fi
    run_sh "printf '%s\n' $(printf '%q' "${line}") >> /etc/mdadm.conf"
    log_ok "Appended ${md_dev} (${uuid:-no-uuid}) to /etc/mdadm.conf (deduplicated)."
}

configure_dedicated_fs() {
    if [[ -n "${TARGET_DEVICE}" && -n "${RAID0_DEVICES}" ]]; then
        die "Specify either --device or --raid0-devices, not both."
    fi
    if [[ -z "${TARGET_DEVICE}" && -z "${RAID0_DEVICES}" ]]; then
        die "--storage-mode dedicated-fs requires --device <dev> or --raid0-devices <dev1,dev2>."
    fi
    if [[ "${DRY_RUN}" -eq 0 && "${CONFIRM_FORMAT}" -ne 1 ]]; then
        die "Refusing destructive format without explicit --confirm-format flag."
    fi

    local mount_dev="${TARGET_DEVICE}"
    local raid_stripe_width=0
    if [[ -n "${RAID0_DEVICES}" ]]; then
        local raid_arr=()
        IFS=',' read -r -a raid_arr <<< "${RAID0_DEVICES}"
        if (( ${#raid_arr[@]} < 2 )); then
            die "--raid0-devices requires at least 2 NVMe devices (got ${#raid_arr[@]})."
        fi
        raid_stripe_width="${#raid_arr[@]}"
        local i j dev
        for (( i = 0; i < ${#raid_arr[@]}; i++ )); do
            dev="${raid_arr[$i]}"
            for (( j = i + 1; j < ${#raid_arr[@]}; j++ )); do
                if [[ "${dev}" == "${raid_arr[$j]}" ]]; then
                    die "Duplicate device '${dev}' in --raid0-devices."
                fi
            done
            assert_device_safe_to_format "${dev}"
        done
        mount_dev="${RAID_MD_DEV}"
        if [[ -e "${mount_dev}" ]]; then
            assert_device_safe_to_format "${mount_dev}"
        fi
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            log_info "[DRY-RUN] WOULD create mdadm RAID0 array ${RAID_MD_DEV} (--chunk=${RAID_CHUNK_KB}K) from ${raid_arr[*]} (NOT executed)"
            log_info "[DRY-RUN] WOULD persist array config (deduplicated): mdadm --detail --brief ${RAID_MD_DEV} >> /etc/mdadm.conf"
        else
            confirm_action "DESTROY ALL DATA on ${raid_arr[*]} and build RAID0 ${RAID_MD_DEV} (chunk=${RAID_CHUNK_KB}K)?" || die "Aborted."
            run_cmd mdadm --create "${RAID_MD_DEV}" --level=0 --chunk="${RAID_CHUNK_KB}K" --raid-devices="${raid_stripe_width}" "${raid_arr[@]}"
            persist_mdadm_conf "${RAID_MD_DEV}"
        fi
    else
        assert_device_safe_to_format "${TARGET_DEVICE}"
        if [[ "${DRY_RUN}" -eq 0 ]]; then
            confirm_action "DESTROY ALL DATA on ${TARGET_DEVICE} and format as ${FS_TYPE}?" || die "Aborted."
        fi
    fi

    local xfs_geom=()
    local xfs_geom_str=""
    if (( raid_stripe_width >= 2 )); then
        xfs_geom=(-d "su=${RAID_CHUNK_KB}k,sw=${raid_stripe_width}")
        xfs_geom_str="-d su=${RAID_CHUNK_KB}k,sw=${raid_stripe_width} "
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        if [[ "${FS_TYPE}" == "xfs" ]]; then
            log_info "[DRY-RUN] WOULD format: mkfs.xfs -f -L emoe-models -s size=4096 ${xfs_geom_str}${mount_dev}"
        else
            log_info "[DRY-RUN] WOULD format: mkfs.ext4 -F -L emoe-models -b 4096 -m 0 ${mount_dev}"
        fi
        local dry_opts="defaults,noatime,nodiratime,logbufs=8,logbsize=256k,largeio"
        if [[ "${FS_TYPE}" == "ext4" ]]; then
            dry_opts="defaults,noatime,nodiratime,data=ordered"
        fi
        log_info "[DRY-RUN] WOULD mount ${mount_dev} on ${MODELS_DIR} with options ${dry_opts} (and append UUID to /etc/fstab)"
        return 0
    fi

    if [[ "${FS_TYPE}" == "xfs" ]]; then
        run_cmd mkfs.xfs -f -L emoe-models -s size=4096 ${xfs_geom[@]+"${xfs_geom[@]}"} "${mount_dev}"
    else
        run_cmd mkfs.ext4 -F -L emoe-models -b 4096 -m 0 "${mount_dev}"
    fi

    ensure_dir "${MODELS_DIR}" 0755
    local uuid fstab_opts fstab_line
    uuid="$(blkid -s UUID -o value "${mount_dev}")"
    if [[ "${FS_TYPE}" == "xfs" ]]; then
        fstab_opts="defaults,noatime,nodiratime,logbufs=8,logbsize=256k,largeio"
    else
        fstab_opts="defaults,noatime,nodiratime,data=ordered"
    fi
    fstab_line="UUID=${uuid}  ${MODELS_DIR}  ${FS_TYPE}  ${fstab_opts}  0  2"
    if ! grep -qF "UUID=${uuid}" /etc/fstab 2>/dev/null; then
        run_sh "printf '%s\n' $(printf '%q' "${fstab_line}") >> /etc/fstab"
    fi
    run_cmd mount "${MODELS_DIR}"
    log_ok "Mounted dedicated ${FS_TYPE} volume ${mount_dev} at ${MODELS_DIR}"
}

install_io_tuning() {
    local cfg_dir="${APPLIANCE_DIR}/config"

    install_file_if_changed "${cfg_dir}/60-nvme-scheduler.rules" "/etc/udev/rules.d/60-nvme-scheduler.rules" 0644
    install_file_if_changed "${cfg_dir}/99-emoe-limits.conf" "/etc/security/limits.d/99-emoe-limits.conf" 0644
    install_file_if_changed "${cfg_dir}/99-emoe-inference.conf" "/etc/sysctl.d/99-emoe-inference.conf" 0644

    # Override hugepages count cleanly if caller customized --hugepages.
    # Named 99-emoe-zz-hugepages.conf so it sorts AFTER 99-emoe-inference.conf.
    write_file_content "/etc/sysctl.d/99-emoe-zz-hugepages.conf" 0644 "vm.nr_hugepages = ${HUGEPAGES_2M}\n"

    run_cmd udevadm control --reload-rules
    run_cmd udevadm trigger --subsystem-match=block
    run_cmd sysctl --system

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log_info "[DRY-RUN] set CPU scaling_governor=performance on /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
    else
        local gov
        for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
            if [[ -w "${gov}" ]]; then
                printf 'performance\n' > "${gov}"
            fi
        done
        log_ok "Set CPU scaling governor to performance."
    fi
}

main() {
    require_linux_unless_dry_run "02-storage-io.sh"
    require_root_unless_dry_run

    log_step "Configuring storage & I/O tuning (mode=${STORAGE_MODE}, models_dir=${MODELS_DIR}, hugepages=${HUGEPAGES_2M})"

    case "${STORAGE_MODE}" in
        btrfs-nocow)
            configure_btrfs_nocow
            ;;
        dedicated-fs)
            configure_dedicated_fs
            ;;
    esac

    install_io_tuning

    mark_step_done "02-storage-io"
    log_ok "Storage & I/O tuning complete."
}

main
