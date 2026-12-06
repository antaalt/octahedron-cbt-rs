// Conforming split of bisectors (CBT 2024 port, step 3).
// Requires: cbt.wgsl, cbt_allocator.wgsl, bisector.wgsl
//
// A split round is four kernels, each with one thread per active slot (indirect dispatch from
// `Cbt::active_dispatch_args`), followed by a CBT reduction + update:
//
// 1. bisector_propagate: a bisector with BISECTOR_REQUEST_SPLIT whose twin is one level coarser
//                       (its twin's twin is not itself) can't split before its twin: it walks
//                       the chain of coarser twins and requests their split (neighbor
//                       propagation). The chain ends on a diamond or a boundary.
// 2. bisector_decide:   a requested bisector whose twin is its twin's twin (a "diamond", the two
//                       triangles sharing their longest edge) or that has no twin marks the
//                       diamond with BISECTOR_SPLIT. Others wait: their chain resolves one level
//                       per round, from the coarsest end.
//                       Splitting whole diamonds only never creates T-junctions: the new vertex
//                       is the midpoint of the edge the two halves share.
// 3. bisector_allocate: the diamond leader (lowest slot) reserves 4 slots (2 on a boundary). On
//                       failure it unmarks the diamond, which retries in a later round.
//                       Then it allocates the 2 children of each half.
// 4. bisector_link:     a split bisector writes its children (heap IDs and neighbors) and
//                       releases its slot. A bisector that isn't split redirects its pointers
//                       to split neighbors to the right child.
//                       Each thread writes only its own record (kept bisectors) or its own
//                       children (split ones), and reads only split parents: no data race.
//
// Children of P = (v0, v1, v2), m = (v0 + v2) / 2, with Q = twin(P) split in the same diamond:
//   c0 = (v0, m, v1): heap ID 2h,     prev = Q.c1, next = c1, twin = across P.prev
//   c1 = (v1, m, v2): heap ID 2h + 1, prev = c0, next = Q.c0, twin = across P.next
// The longest edge of a child is a leg of P, the neighbor across it is either kept (it then
// points back to the child) or split in the same round (then its child on that edge).

@group(0) @binding(0) var<storage, read_write> u_heap: array<u32>;
@group(0) @binding(1) var<storage, read> u_cbt_slots: array<u32>;
@group(0) @binding(2) var<storage, read_write> u_cbt_allocator: CbtAllocator;
@group(0) @binding(3) var<storage, read_write> u_bisectors: array<Bisector>;
@group(0) @binding(4) var<storage, read_write> u_commands: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> u_children: array<vec2<u32>>;

fn heap_read(index: u32) -> u32 { return u_heap[index]; }
fn heap_write(index: u32, value: u32) { u_heap[index] = value; }

// Slot handled by this thread, or BISECTOR_NONE past the active count.
fn active_slot_of_thread(global_id: vec3<u32>, num_workgroups: vec3<u32>) -> u32 {
    let thread = cbt_thread_index(global_id, num_workgroups, CBT_ACTIVE_GROUP_SIZE);
    if (thread >= cbt_active_count()) {
        return BISECTOR_NONE;
    }
    return cbt_active_slot(thread);
}

fn is_split(slot: u32) -> bool {
    return (atomicLoad(&u_commands[slot]) & BISECTOR_SPLIT) != 0u;
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_clear_commands(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let slot = active_slot_of_thread(global_id, num_workgroups);
    if (slot != BISECTOR_NONE) {
        atomicStore(&u_commands[slot], 0u);
    }
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_propagate(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let slot = active_slot_of_thread(global_id, num_workgroups);
    if (slot == BISECTOR_NONE || (atomicLoad(&u_commands[slot]) & BISECTOR_REQUEST_SPLIT) == 0u) {
        return;
    }
    // Each step goes one level coarser: at most 64 steps.
    var current = slot;
    for (var i = 0u; i < 64u; i++) {
        let twin = u_bisectors[current].twin;
        if (twin == BISECTOR_NONE || u_bisectors[twin].twin == current) {
            break;
        }
        // Stop if another chain already passed there (it continues it).
        if ((atomicOr(&u_commands[twin], BISECTOR_REQUEST_SPLIT) & BISECTOR_REQUEST_SPLIT) != 0u) {
            break;
        }
        current = twin;
    }
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_decide(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let slot = active_slot_of_thread(global_id, num_workgroups);
    if (slot == BISECTOR_NONE || (atomicLoad(&u_commands[slot]) & BISECTOR_REQUEST_SPLIT) == 0u) {
        return;
    }
    let twin = u_bisectors[slot].twin;
    if (twin == BISECTOR_NONE) {
        atomicOr(&u_commands[slot], BISECTOR_SPLIT);
    } else if (u_bisectors[twin].twin == slot) {
        atomicOr(&u_commands[slot], BISECTOR_SPLIT);
        atomicOr(&u_commands[twin], BISECTOR_SPLIT);
    }
}

fn allocate_children(slot: u32) {
    let children = vec2<u32>(cbt_allocate(), cbt_allocate());
    u_children[slot] = children;
    atomicStore(&u_commands[children.x], 0u);
    atomicStore(&u_commands[children.y], 0u);
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_allocate(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let slot = active_slot_of_thread(global_id, num_workgroups);
    if (slot == BISECTOR_NONE || !is_split(slot)) {
        return;
    }
    let twin = u_bisectors[slot].twin;
    if (twin != BISECTOR_NONE && twin < slot) {
        return; // the twin leads the diamond
    }
    let count = select(4u, 2u, twin == BISECTOR_NONE);
    if (!cbt_reserve(count)) {
        atomicAnd(&u_commands[slot], ~BISECTOR_SPLIT);
        if (twin != BISECTOR_NONE) {
            atomicAnd(&u_commands[twin], ~BISECTOR_SPLIT);
        }
        return;
    }
    allocate_children(slot);
    if (twin != BISECTOR_NONE) {
        allocate_children(twin);
    }
}

// Child of the diamond partner `twin` sharing half of the longest edge (see header).
fn partner_child(twin: u32, child: u32) -> u32 {
    if (twin == BISECTOR_NONE) {
        return BISECTOR_NONE;
    }
    return u_children[twin][child];
}

// Neighbor of a child of `parent` across one of its legs, whose other side is `neighbor`.
fn leg_neighbor(neighbor: u32, parent: u32) -> u32 {
    if (neighbor == BISECTOR_NONE || !is_split(neighbor)) {
        return neighbor;
    }
    // Split in another diamond: the edge is one of its legs (prev -> c0, next -> c1).
    return select(u_children[neighbor].y, u_children[neighbor].x, u_bisectors[neighbor].prev == parent);
}

// For a kept bisector: the slot to point at instead of `neighbor`.
fn redirect(neighbor: u32, slot: u32) -> u32 {
    if (neighbor == BISECTOR_NONE || !is_split(neighbor)) {
        return neighbor;
    }
    // A split neighbor never has the kept bisector as twin (they would form a diamond).
    return select(u_children[neighbor].y, u_children[neighbor].x, u_bisectors[neighbor].prev == slot);
}

@compute @workgroup_size(CBT_ACTIVE_GROUP_SIZE)
fn bisector_link(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let slot = active_slot_of_thread(global_id, num_workgroups);
    if (slot == BISECTOR_NONE) {
        return;
    }
    let parent = u_bisectors[slot];
    if (is_split(slot)) {
        let children = u_children[slot];
        let heap_id = heap_id_shift_left(parent.heap_id);
        u_bisectors[children.x] = Bisector(
            heap_id,
            children.y,                               // next
            partner_child(parent.twin, 1u),           // prev
            leg_neighbor(parent.prev, slot),          // twin
            0u,
        );
        u_bisectors[children.y] = Bisector(
            heap_id | vec2<u32>(1u, 0u),
            partner_child(parent.twin, 0u),           // next
            children.x,                               // prev
            leg_neighbor(parent.next, slot),          // twin
            0u,
        );
        cbt_release(slot);
    } else {
        let next = redirect(parent.next, slot);
        let prev = redirect(parent.prev, slot);
        let twin = redirect(parent.twin, slot);
        if (next != parent.next) { u_bisectors[slot].next = next; }
        if (prev != parent.prev) { u_bisectors[slot].prev = prev; }
        if (twin != parent.twin) { u_bisectors[slot].twin = twin; }
    }
}
