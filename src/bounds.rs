//! A trait for the bounding volumes that a [`Bvh2`](crate::bvh2::Bvh2) can be built from.

use std::fmt::Debug;

use bytemuck::Pod;

use crate::bvh2::node::SmallBvh2Node;

/// A trait for bounding volumes that a [`Bvh2`](crate::bvh2::Bvh2) can be built from.
///
/// Implemented for [`Aabb`](crate::aabb::Aabb), but can also be implemented for other types, like a 2D AABB.
/// Ray traversal, [`CwBvh`](crate::cwbvh::CwBvh), and spatial splits only support [`Aabb`](crate::aabb::Aabb).
pub trait Bounds: Pod + PartialEq + Debug + Send + Sync {
    /// The type used for points, `Vec3A` for [`Aabb`](crate::aabb::Aabb).
    type Point: Copy + Send + Sync;

    /// Precomputed data for encoding morton codes, see [`Bounds::morton_space()`].
    type MortonSpace: Copy + Send + Sync;

    /// The type of [`SmallBvh2Node::min`], `Vec3` for [`Aabb`](crate::aabb::Aabb).
    ///
    /// Only used with the `small_bvh2_node` feature, but always required.
    type Min: Pod + Debug + Send + Sync;

    /// The type of [`SmallBvh2Node::max`], `Vec3` for [`Aabb`](crate::aabb::Aabb).
    type Max: Pod + Debug + Send + Sync;

    /// Invalid (empty) bounds with min set to the maximum possible value
    /// and max set to the minimum possible value.
    ///
    /// The union of this and any other bounds must be equal to the other bounds.
    const EMPTY: Self;

    /// Returns the union of these bounds and other bounds.
    #[must_use]
    fn union(&self, other: &Self) -> Self;

    /// Checks if these bounds intersect other bounds.
    fn intersects(&self, other: &Self) -> bool;

    /// Checks if these bounds fully contain other bounds.
    fn contains(&self, other: &Self) -> bool;

    /// Checks if the bounds contain the given point.
    fn contains_point(&self, point: Self::Point) -> bool;

    /// Returns the center point of the bounds.
    fn center(&self) -> Self::Point;

    /// Returns the squared distance between the centers of these bounds and other bounds.
    fn center_distance_squared(&self, other: &Self) -> f32;

    /// Returns the SAH cost of the bounds.
    /// This should be half the surface area in 3D, or half the perimeter in 2D.
    fn cost(&self) -> f32;

    /// Checks if any component of the bounds is NaN. Only used in debug assertions.
    fn is_nan(&self) -> bool;

    /// Computes the data needed to encode morton codes for bounds contained in `total`.
    /// Used for the ploc radix sort.
    fn morton_space(total: &Self) -> Self::MortonSpace;

    /// Encodes the center of the bounds into a u64 morton value.
    /// Used with [`SortPrecision::U64`](crate::ploc::SortPrecision::U64).
    fn morton_u64(&self, space: &Self::MortonSpace) -> u64;

    /// Encodes the center of the bounds into a u128 morton value.
    /// Used with [`SortPrecision::U128`](crate::ploc::SortPrecision::U128).
    fn morton_u128(&self, space: &Self::MortonSpace) -> u128;

    /// Gets the bounds from the min and max of `node`.
    /// Takes the whole node so that it can just be cast to `Self` if the layout allows it.
    fn from_node(node: &SmallBvh2Node<Self>) -> Self;

    /// Sets the min and max of `node` to these bounds.
    /// Must not change `prim_count` or `first_index`.
    fn write_to_node(&self, node: &mut SmallBvh2Node<Self>);
}
