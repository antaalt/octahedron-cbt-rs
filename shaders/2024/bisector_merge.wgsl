// Merge of bisectors (CBT 2024 port, step 4): the inverse of a diamond split.
// Requires: bisector_split.wgsl (same module: bindings and helpers)
//
// A merge round is, with one thread per active slot, after the classification:
//
// 1. bisector_propagate (bisector_split.wgsl): marks the chains of split requests, so that
//    the merge can see every bisector that is going to split.
// 2. bisector_merge_decide: finds the merge group of a bisector requesting a merge: the 4
//    children of a split diamond (2 on a boundary), recognized from their links:
//        P.c0 (heap ID 2p)  --next-->  P.c1 (2p + 1)     siblings, through their shared leg
//        Q.c0 (2q)          --next-->  Q.c1 (2q + 1)
//        P.c0.prev = Q.c1, P.c1.next = Q.c0              halves of the shared longest edge
//    The group merges when all of its members request it, none of them or of their outer
//    neighbors requests a split (that split would undo the merge), and they are all leaves.
//    The group's lowest slot leads and marks the members with BISECTOR_MERGE. The c1 children
//    also get BISECTOR_MERGE_TO_SIBLING: their parent is restored in their sibling's slot.
// 3. bisector_merge_apply: a c0 child turns into its parent, in place (no allocation, so no
//    reservation); a c1 child releases its slot; a kept bisector redirects its links to merged
//    neighbors to their parent. Only the c0 records are written, and only by their own
//    thread; other threads read c1 records only, so there is no data race.
//
// Merging any set of groups keeps the triangulation conforming: the removed vertex (the
// midpoint of the diamond's longest edge) belongs to the 4 children only, and each restored
// leg is the longest edge of the child that had it.

fn wants_merge(slot: u32) -> bool {
    let command = atomicLoad(&u_commands[slot]);
    return (command & BISECTOR_REQUEST_MERGE) != 0u && (command & BISECTOR_REQUEST_SPLIT) == 0u;
}

fn requests_split(slot: u32) -> bool {
    return slot != BISECTOR_NONE && (atomicLoad(&u_commands[slot]) & BISECTOR_REQUEST_SPLIT) != 0u;
}

// c0 and c1 are two leaf siblings (heap IDs 2p and 2p + 1) linked by their shared leg.
fn is_sibling_pair(c0: u32, c1: u32) -> bool {
    if (c0 == BISECTOR_NONE || c1 == BISECTOR_NONE) {
        return false;
    }
    let h0 = u_bisectors[c0].heap_id;
    let h1 = u_bisectors[c1].heap_id;
    return (h0.x & 1u) == 0u && h1.x == (h0.x | 1u) && h1.y == h0.y
        && u_bisectors[c0].next == c1 && u_bisectors[c1].prev == c0;
}

// The outer neighbor of a group member (across its longest edge, a leg of the parent) blocks
// the merge if it is going to split.
fn group_member_can_merge(slot: u32) -> bool {
    return wants_merge(slot) && !requests_split(u_bisectors[slot].twin);
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_merge_decide(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let slot = active_slot_of_thread(global_id, num_workgroups);
    if (slot == BISECTOR_NONE || !wants_merge(slot)) {
        return;
    }
    let heap_id = u_bisectors[slot].heap_id;
    if (bisector_depth(heap_id) == 0u) {
        return; // base triangle
    }
    var c0 = slot;
    var c1 = u_bisectors[slot].next;
    if ((heap_id.x & 1u) == 1u) {
        c0 = u_bisectors[slot].prev;
        c1 = slot;
    }
    if (!is_sibling_pair(c0, c1)) {
        return; // the sibling was split
    }
    let q1 = u_bisectors[c0].prev;
    let q0 = u_bisectors[c1].next;
    if ((q0 == BISECTOR_NONE) != (q1 == BISECTOR_NONE)) {
        return;
    }
    let has_partner = q0 != BISECTOR_NONE;
    if (has_partner) {
        if (!is_sibling_pair(q0, q1) || u_bisectors[q1].next != c0 || u_bisectors[q0].prev != c1
            || heap_id_msb(u_bisectors[q0].heap_id) != heap_id_msb(u_bisectors[c0].heap_id)) {
            return; // the partner pair was split or merged
        }
    }
    // BISECTOR_NONE is the largest u32: min() ignores a missing partner.
    if (slot != min(min(c0, c1), min(q0, q1))) {
        return; // not the leader
    }
    if (!group_member_can_merge(c0) || !group_member_can_merge(c1)) {
        return;
    }
    if (has_partner && (!group_member_can_merge(q0) || !group_member_can_merge(q1))) {
        return;
    }
    atomicOr(&u_commands[c0], BISECTOR_MERGE);
    atomicOr(&u_commands[c1], BISECTOR_MERGE | BISECTOR_MERGE_TO_SIBLING);
    if (has_partner) {
        atomicOr(&u_commands[q0], BISECTOR_MERGE);
        atomicOr(&u_commands[q1], BISECTOR_MERGE | BISECTOR_MERGE_TO_SIBLING);
    }
}

// Slot of `neighbor` after the merges of this round.
fn merged_slot(neighbor: u32) -> u32 {
    if (neighbor == BISECTOR_NONE) {
        return neighbor;
    }
    let command = atomicLoad(&u_commands[neighbor]);
    if ((command & BISECTOR_MERGE_TO_SIBLING) != 0u) {
        return u_bisectors[neighbor].prev; // c1 record: never written in this kernel
    }
    return neighbor; // kept, or a c0 that becomes its parent in place
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_merge_apply(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let slot = active_slot_of_thread(global_id, num_workgroups);
    if (slot == BISECTOR_NONE) {
        return;
    }
    let command = atomicLoad(&u_commands[slot]);
    let own = u_bisectors[slot];
    if ((command & BISECTOR_MERGE_TO_SIBLING) != 0u) {
        cbt_release(slot);
    } else if ((command & BISECTOR_MERGE) != 0u) {
        // c0 -> parent: prev / next are the outer neighbors of c0 / c1 (see the split table).
        let c1 = u_bisectors[own.next];
        u_bisectors[slot] = Bisector(
            heap_id_shift_right(own.heap_id, 1u),
            merged_slot(c1.twin),   // next
            merged_slot(own.twin),  // prev
            c1.next,                // twin: the partner's c0, restored in place too
            0u,
        );
    } else {
        let next = merged_slot(own.next);
        let prev = merged_slot(own.prev);
        let twin = merged_slot(own.twin);
        if (next != own.next) { u_bisectors[slot].next = next; }
        if (prev != own.prev) { u_bisectors[slot].prev = prev; }
        if (twin != own.twin) { u_bisectors[slot].twin = twin; }
    }
}
