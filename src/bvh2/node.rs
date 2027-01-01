use bytemuck::{Pod, Zeroable};

use crate::{aabb::Aabb, bounds::Bounds};

static_assertions::assert_eq_size!(SmallBvh2Node, Aabb);
static_assertions::assert_eq_align!(SmallBvh2Node, Aabb);
#[cfg(not(feature = "small_bvh2_node"))]
static_assertions::const_assert_eq!(size_of::<Bvh2Node>(), 48);
#[cfg(not(feature = "small_bvh2_node"))]
static_assertions::assert_eq_align!(Bvh2Node, Aabb);

/// A node in the Bvh2, can be an inner node or leaf.
#[cfg(feature = "small_bvh2_node")]
pub type Bvh2Node<B = Aabb> = SmallBvh2Node<B>;

/// The layout of [`Bvh2Node`] with the `small_bvh2_node` feature.
///
/// Always available so that [`Bounds`] doesn't depend on which features are enabled.
/// Only needed for implementing [`Bounds`], use [`Bvh2Node`] otherwise.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SmallBvh2Node<B: Bounds = Aabb> {
    /// Zero sized, only used to give the node the same alignment as the bounds.
    pub align: [B; 0],
    /// The bounding box minimum coordinate for the primitive(s) contained in this node
    pub min: B::Min,
    /// Number of primitives contained in this node.
    /// If prim_count is 0, this is a inner node.
    /// If prim_count > 0 this node is a leaf node.
    /// Note: CwBvh will clamp to max 3, Bvh2 will clamp to max 255
    ///   partial rebuilds uses u32::MAX to temporarily designate a subtree root.
    pub prim_count: u32,
    /// The bounding box maximum coordinate for the primitive(s) contained in this node
    pub max: B::Max,
    /// The index of the first child Aabb or primitive.
    /// If this node is an inner node the first child will be at `nodes[first_index]`, and the second at `nodes[first_index + 1]`.
    /// If this node is a leaf node the first index typically indexes into a primitive_indices list that contains the actual index of the primitive.
    /// The reason for this mapping is that if multiple primitives are contained in this node, they need to have their indices layed out contiguously.
    /// To avoid this indirection we have two options:
    /// 1. Layout the primitives in the order of the primitive_indices mapping so that this can index directly into the primitive list.
    /// 2. Only allow one primitive per node and write back the original mapping to the bvh node list.
    pub first_index: u32,
}

#[cfg(not(feature = "small_bvh2_node"))]
/// A node in the Bvh2, can be an inner node or leaf.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Bvh2Node<B: Bounds = Aabb> {
    /// The bounding box for the primitive(s) contained in this node
    pub aabb: B,
    /// Number of primitives contained in this node.
    /// If prim_count is 0, this is a inner node.
    /// If prim_count > 0 this node is a leaf node.
    /// Note: CwBvh will clamp to max 3, Bvh2 will clamp to max 255
    ///   partial rebuilds uses u32::MAX to temporarily designate a subtree root.
    pub prim_count: u32,
    /// The index of the first child Aabb or primitive.
    /// If this node is an inner node the first child will be at `nodes[first_index]`, and the second at `nodes[first_index + 1]`.
    /// If this node is a leaf node the first index typically indexes into a primitive_indices list that contains the actual index of the primitive.
    /// The reason for this mapping is that if multiple primitives are contained in this node, they need to have their indices layed out contiguously.
    /// To avoid this indirection we have two options:
    /// 1. Layout the primitives in the order of the primitive_indices mapping so that this can index directly into the primitive list.
    /// 2. Only allow one primitive per node and write back the original mapping to the bvh node list.
    pub first_index: u32,
    /// With the aabb, prim_count, and first_index, this struct was already padded out to 48 bytes. These meta fields
    /// allow the user to access this otherwise unused space.
    pub meta1: u32,
    /// With the aabb, prim_count, and first_index, this struct was already padded out to 48 bytes. These meta fields
    /// allow the user to access this otherwise unused space.
    pub meta2: u32,
}

// SAFETY: All fields are Zeroable.
unsafe impl<B: Bounds> Zeroable for SmallBvh2Node<B> {}
#[cfg(not(feature = "small_bvh2_node"))]
unsafe impl<B: Bounds> Zeroable for Bvh2Node<B> {}

// SAFETY: All fields are Pod and there is no padding between them, see size assertions above.
// Not implemented for all `B` since the node could have padding.
unsafe impl Pod for SmallBvh2Node<Aabb> {}
#[cfg(not(feature = "small_bvh2_node"))]
unsafe impl Pod for Bvh2Node<Aabb> {}

impl<B: Bounds> Default for Bvh2Node<B> {
    #[inline(always)]
    fn default() -> Self {
        Zeroable::zeroed()
    }
}

impl<B: Bounds> Bvh2Node<B> {
    #[inline(always)]
    pub fn new(aabb: B, prim_count: u32, first_index: u32) -> Self {
        let mut node = Self::default();
        node.set_aabb(aabb);
        node.prim_count = prim_count;
        node.first_index = first_index;
        node
    }

    #[cfg(feature = "small_bvh2_node")]
    #[inline(always)]
    pub fn aabb(&self) -> B {
        B::from_node(self)
    }

    #[cfg(not(feature = "small_bvh2_node"))]
    #[inline(always)]
    pub fn aabb(&self) -> B {
        self.aabb
    }

    #[cfg(feature = "small_bvh2_node")]
    #[inline(always)]
    pub fn set_aabb(&mut self, aabb: B) {
        aabb.write_to_node(self);
    }

    #[cfg(not(feature = "small_bvh2_node"))]
    #[inline(always)]
    pub fn set_aabb(&mut self, aabb: B) {
        self.aabb = aabb;
    }

    #[inline(always)]
    /// Also returns true for invalid nodes. If that matters in the context you are using this also check
    /// Bvh2::is_invalid (used internally for partial BVH rebuilds)
    pub fn is_leaf(&self) -> bool {
        self.prim_count != 0
    }

    #[inline(always)]
    /// Used internally for partial BVH rebuilds. Does not usually need to be checked. Currently, a bvh will only
    /// temporarily contain any invalid nodes.
    pub fn valid(&self) -> bool {
        (self.prim_count & 0b10000000000000000000000000000000) == 0
    }

    #[inline(always)]
    /// Used internally for partial BVH rebuilds.
    pub fn set_invalid(&mut self) {
        self.prim_count |= 0b10000000000000000000000000000000
    }

    #[inline(always)]
    /// Used internally for partial BVH rebuilds.
    pub fn set_valid(&mut self) {
        self.prim_count &= 0b01111111111111111111111111111111
    }

    #[inline(always)]
    pub fn make_inner(&mut self, first_index: u32) {
        self.prim_count = 0;
        self.first_index = first_index;
    }
}

// These are the same for all bounds types, so they are only implemented for the default one.
// Otherwise calls would need to specify the type, like `Bvh2Node::<Aabb>::get_sibling_id(node_id)`.
impl Bvh2Node {
    #[inline(always)]
    pub fn is_left_sibling(node_id: usize) -> bool {
        node_id % 2 == 1
    }
    #[inline(always)]
    pub fn get_sibling_id(node_id: usize) -> usize {
        if Self::is_left_sibling(node_id) {
            node_id + 1
        } else {
            node_id - 1
        }
    }
    #[inline(always)]
    pub fn get_left_sibling_id(node_id: usize) -> usize {
        if Self::is_left_sibling(node_id) {
            node_id
        } else {
            node_id - 1
        }
    }
    #[inline(always)]
    pub fn get_right_sibling_id(node_id: usize) -> usize {
        if Self::is_left_sibling(node_id) {
            node_id + 1
        } else {
            node_id
        }
    }

    #[inline(always)]
    pub fn is_left_sibling32(node_id: u32) -> bool {
        node_id % 2 == 1
    }
    #[inline(always)]
    pub fn get_sibling_id32(node_id: u32) -> u32 {
        if Self::is_left_sibling32(node_id) {
            node_id + 1
        } else {
            node_id - 1
        }
    }
    #[inline(always)]
    pub fn get_left_sibling_id32(node_id: u32) -> u32 {
        if Self::is_left_sibling32(node_id) {
            node_id
        } else {
            node_id - 1
        }
    }
    #[inline(always)]
    pub fn get_right_sibling_id32(node_id: u32) -> u32 {
        if Self::is_left_sibling32(node_id) {
            node_id + 1
        } else {
            node_id
        }
    }
}
