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
CONFIRM_FORMAT=0
HUGEPAGES_2M=2048

usage() {
    cat <<'EOF'
Usage: 02-storage-io.sh [OPTIONS]

Configures model storage and Linux I/O tuning:
  - btrfs-nocow (default, non-destructive): mkdir -p /models && chattr +C /models
  - dedicated-fs (destructive, opt-in): XFS or ext4 (noatime) or dual-NVMe mdadm RAID0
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
  --hugepages <count>       2 MiB hugepages count (default: 2048 = 4 GiB staging pool)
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
        log_info "[DRY-RUN] check filesystem of ${MODELS_DIR} and run: chattr +C ${MODELS_DIR}"
        log_info "[DRY-RUN] verify No_COW attribute via: lsattr -d ${MODELS_DIR}"
        return 0
    fi
    local fs_type=""
    if have_cmd findmnt; then
        fs_type="$(findmnt -no FSTYPE --target "${MODELS_DIR}" 2>/dev/null || true)"
    fi
    if [[ "${fs_type}" == "btrfs" || -z "${fs_type}" ]]; then
        if [[ -n "$(ls -A "${MODELS_DIR}" 2>/dev/null || true)" ]]; then
            log_warn "${MODELS_DIR} is non-empty; chattr +C applies only to NEW files created afterward."
        fi
        run_cmd chattr +C "${MODELS_DIR}"
        log_ok "Enabled btrfs No_COW (chattr +C) on ${MODELS_DIR} for optimal O_DIRECT performance."
    else
        log_info "${MODELS_DIR} is on '${fs_type}' (not btrfs); skipping chattr +C."
    fi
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
    if [[ -n "${RAID0_DEVICES}" ]]; then
        local raid_arr=()
        IFS=',' read -r -a raid_arr <<< "${RAID0_DEVICES}"
        if (( ${#raid_arr[@]} < 2 )); then
            die "--raid0-devices requires at least 2 NVMe devices (got ${#raid_arr[@]})."
        fi
        mount_dev="${RAID_MD_DEV}"
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            log_info "[DRY-RUN] WOULD create mdadm RAID0 array ${RAID_MD_DEV} (--chunk=256K) from ${raid_arr[*]} (NOT executed)"
            log_info "[DRY-RUN] WOULD persist array config: mdadm --detail --scan >> /etc/mdadm.conf"
        else
            confirm_action "DESTROY ALL DATA on ${raid_arr[*]} and build RAID0 ${RAID_MD_DEV}?" || die "Aborted."
            run_cmd mdadm --create "${RAID_MD_DEV}" --level=0 --chunk=256K --raid-devices="${#raid_arr[@]}" "${raid_arr[@]}"
            run_sh "mdadm --detail --scan > /etc/mdadm.conf"
        fi
    else
        if [[ "${DRY_RUN}" -eq 0 ]]; then
            confirm_action "DESTROY ALL DATA on ${TARGET_DEVICE} and format as ${FS_TYPE}?" || die "Aborted."
        fi
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        if [[ "${FS_TYPE}" == "xfs" ]]; then
            log_info "[DRY-RUN] WOULD format: mkfs.xfs -f -L emoe-models -s size=4096 ${mount_dev}"
        else
            log_info "[DRY-RUN] WOULD format: mkfs.ext4 -F -L emoe-models -b 4096 -m 0 ${mount_dev}"
        fi
        log_info "[DRY-RUN] WOULD mount ${mount_dev} on ${MODELS_DIR} with options noatime,nodiratime (and logrotate/fstab entry)"
        return 0
    fi

    if [[ "${FS_TYPE}" == "xfs" ]]; then
        run_cmd mkfs.xfs -f -L emoe-models -s size=4096 "${mount_dev}"
    else
        run_cmd mkfs.ext4 -F -L emoe-models -b 4096 -m 0 "${mount_dev}"
    fi

    ensure_dir "${MODELS_DIR}" 0755
    local uuid fstab_opts fstab_line
    uuid="$(blkid -s UUID -o value "${mount_dev}")"
    if [[ "${FS_TYPE}" == "xfs" ]]; then
        fstab_opts="defaults,noatime,nodiratime,logbufs=8,logbsize=256k,largeio"
    else
        fstab_opts="defaults,noatime,nodiratime,data=writeback"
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
