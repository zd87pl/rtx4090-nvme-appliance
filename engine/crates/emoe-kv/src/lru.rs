//! Safe O(1) index-backed exact-LRU doubly-linked list.

use std::collections::HashMap;
use std::hash::Hash;

#[derive(Debug, Clone)]
struct Node<K, V> {
    key: K,
    val: V,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Exact-LRU map with O(1) lookup, touch, push-MRU, remove, and pop-LRU.
/// Arena-backed with zero `unsafe` code (head = LRU victim, tail = MRU).
#[derive(Debug, Clone)]
pub struct ExactLru<K: Eq + Hash + Copy, V> {
    nodes: Vec<Option<Node<K, V>>>,
    free: Vec<usize>,
    map: HashMap<K, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K: Eq + Hash + Copy, V> Default for ExactLru<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash + Copy, V> ExactLru<K, V> {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            map: HashMap::new(),
            head: None,
            tail: None,
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        let &idx = self.map.get(key)?;
        self.nodes[idx].as_ref().map(|n| &n.val)
    }

    /// Promote `key` to the MRU tail and return a mutable reference to its value. O(1).
    pub fn touch_mut(&mut self, key: &K) -> Option<&mut V> {
        let &idx = self.map.get(key)?;
        self.move_to_tail(idx);
        self.nodes[idx].as_mut().map(|n| &mut n.val)
    }

    /// Insert `(key, val)` at the MRU tail. If `key` existed, replaces its value, promotes to MRU,
    /// and returns the previous value. O(1).
    pub fn insert_mru(&mut self, key: K, val: V) -> Option<V> {
        if let Some(&idx) = self.map.get(&key) {
            self.move_to_tail(idx);
            let node = self.nodes[idx].as_mut()?;
            return Some(std::mem::replace(&mut node.val, val));
        }
        let node = Node {
            key,
            val,
            prev: self.tail,
            next: None,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };
        if let Some(t) = self.tail {
            if let Some(tn) = self.nodes[t].as_mut() {
                tn.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
        self.map.insert(key, idx);
        None
    }

    /// Remove and return the value for `key` if present. O(1).
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let idx = self.map.remove(key)?;
        self.unlink(idx);
        let node = self.nodes[idx].take()?;
        self.free.push(idx);
        Some(node.val)
    }

    /// Peek at the least-recently-used `(key, val)` without removing it. O(1).
    pub fn peek_lru(&self) -> Option<(K, &V)> {
        let idx = self.head?;
        let n = self.nodes[idx].as_ref()?;
        Some((n.key, &n.val))
    }

    /// Pop and return the least-recently-used `(key, val)`. O(1).
    pub fn pop_lru(&mut self) -> Option<(K, V)> {
        let idx = self.head?;
        let key = self.nodes[idx].as_ref()?.key;
        self.map.remove(&key);
        self.unlink(idx);
        let node = self.nodes[idx].take()?;
        self.free.push(idx);
        Some((node.key, node.val))
    }

    /// Iterate keys from LRU (oldest) to MRU (newest).
    pub fn iter_lru_to_mru(&self) -> impl Iterator<Item = (K, &V)> {
        let mut cur = self.head;
        std::iter::from_fn(move || {
            let idx = cur?;
            let n = self.nodes[idx].as_ref()?;
            cur = n.next;
            Some((n.key, &n.val))
        })
    }

    fn unlink(&mut self, idx: usize) {
        let (prev, next) = match self.nodes[idx].as_ref() {
            Some(n) => (n.prev, n.next),
            None => return,
        };
        match prev {
            Some(p) => {
                if let Some(pn) = self.nodes[p].as_mut() {
                    pn.next = next;
                }
            }
            None => self.head = next,
        }
        match next {
            Some(n) => {
                if let Some(nn) = self.nodes[n].as_mut() {
                    nn.prev = prev;
                }
            }
            None => self.tail = prev,
        }
        if let Some(node) = self.nodes[idx].as_mut() {
            node.prev = None;
            node.next = None;
        }
    }

    fn move_to_tail(&mut self, idx: usize) {
        if self.tail == Some(idx) {
            return;
        }
        self.unlink(idx);
        if let Some(node) = self.nodes[idx].as_mut() {
            node.prev = self.tail;
            node.next = None;
        }
        if let Some(t) = self.tail {
            if let Some(tn) = self.nodes[t].as_mut() {
                tn.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
    }
}
