//! Tests Bvh2 with a custom 2D Bounds implementation.

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bytemuck::{Pod, Zeroable};
    use glam::{DVec2, Vec2, uvec2, vec2};
    use obvhs::{
        Boundable, BvhBuildParams,
        bounds::Bounds,
        bvh2::{builder::build_bvh2, node::SmallBvh2Node, reinsertion::ReinsertionOptimizer},
        faststack::HeapStack,
        ploc::{
            PlocBuilder, PlocSearchDistance, SortPrecision, rebuild::compute_rebuild_path_flags,
        },
        test_util::sampling::hash_noise,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
    #[repr(C)]
    struct Aabb2d {
        min: Vec2,
        max: Vec2,
    }

    #[derive(Clone, Copy)]
    struct MortonSpace2d {
        scale: DVec2,
        offset: DVec2,
    }

    fn split_by_2(a: u32) -> u64 {
        let mut x = a as u64;
        x = (x | x << 16) & 0x0000ffff0000ffff;
        x = (x | x << 8) & 0x00ff00ff00ff00ff;
        x = (x | x << 4) & 0x0f0f0f0f0f0f0f0f;
        x = (x | x << 2) & 0x3333333333333333;
        x = (x | x << 1) & 0x5555555555555555;
        x
    }

    impl Bounds for Aabb2d {
        type Point = Vec2;
        type MortonSpace = MortonSpace2d;

        type Min = Vec2;
        type Max = Vec2;

        const EMPTY: Self = Self {
            min: Vec2::MAX,
            max: Vec2::MIN,
        };

        fn union(&self, other: &Self) -> Self {
            Self {
                min: self.min.min(other.min),
                max: self.max.max(other.max),
            }
        }

        fn intersects(&self, other: &Self) -> bool {
            (self.min.cmple(other.max) & self.max.cmpge(other.min)).all()
        }

        fn contains(&self, other: &Self) -> bool {
            (self.min.cmple(other.min) & self.max.cmpge(other.max)).all()
        }

        fn contains_point(&self, point: Vec2) -> bool {
            (self.min.cmple(point) & self.max.cmpge(point)).all()
        }

        fn center(&self) -> Vec2 {
            (self.min + self.max) * 0.5
        }

        fn center_distance_squared(&self, other: &Self) -> f32 {
            self.center().distance_squared(other.center())
        }

        fn cost(&self) -> f32 {
            (self.max - self.min).element_sum()
        }

        fn is_nan(&self) -> bool {
            self.min.is_nan() || self.max.is_nan()
        }

        fn morton_space(total: &Self) -> MortonSpace2d {
            let scale = 1.0 / (total.max - total.min).as_dvec2();
            MortonSpace2d {
                scale,
                offset: -total.min.as_dvec2() * scale,
            }
        }

        fn morton_u64(&self, space: &MortonSpace2d) -> u64 {
            let p = (self.center().as_dvec2() * space.scale + space.offset) * (1u64 << 32) as f64;
            split_by_2(p.x as u32) | split_by_2(p.y as u32) << 1
        }

        fn morton_u128(&self, space: &MortonSpace2d) -> u128 {
            // 32 bits per axis is already more than enough for f32, so just use the u64 version.
            self.morton_u64(space) as u128
        }

        fn from_node(node: &SmallBvh2Node<Self>) -> Self {
            Self {
                min: node.min,
                max: node.max,
            }
        }

        fn write_to_node(&self, node: &mut SmallBvh2Node<Self>) {
            node.min = self.min;
            node.max = self.max;
        }
    }

    impl Boundable<Aabb2d> for Aabb2d {
        fn aabb(&self) -> Aabb2d {
            *self
        }
    }

    fn random_aabb(seed: u32) -> Aabb2d {
        let noise = |n| hash_noise(uvec2(seed, n), 0);
        let center = vec2(noise(0), noise(1)) * 100.0;
        let half_size = vec2(noise(2), noise(3)) + 0.01;
        Aabb2d {
            min: center - half_size,
            max: center + half_size,
        }
    }

    #[test]
    pub fn build_and_modify_bvh2d() {
        // Build a Bvh2 with random AABBs, then perform various operations on it and validate the results.

        let mut aabbs: Vec<_> = (0..1000).map(random_aabb).collect();
        let build_params = BvhBuildParams::medium_build();
        let mut bvh = build_bvh2(&aabbs, build_params, &mut Duration::default());
        bvh.validate(&aabbs, false, false);

        let mut stack = HeapStack::new_with_capacity(1000);
        for id in 1000..1200 {
            aabbs.push(random_aabb(id));
            if id % 2 == 0 {
                bvh.insert_primitive(aabbs[id as usize], id);
            } else {
                bvh.insert_primitive_precise(aabbs[id as usize], id, &mut stack);
            }
        }
        bvh.validate(&aabbs, false, false);

        for id in (0..1200).step_by(3) {
            bvh.remove_primitive(id);
            aabbs[id as usize] = random_aabb(id + 2000);
            bvh.insert_primitive(aabbs[id as usize], id);
        }
        bvh.validate(&aabbs, false, false);

        // The leaves of inserted primitives only contain that primitive, so they can be moved.
        for id in 1000..1200 {
            aabbs[id as usize] = random_aabb(id + 4000);
            bvh.move_primitive(aabbs[id as usize], id);
        }
        bvh.validate(&aabbs, false, false);

        ReinsertionOptimizer::default().run(&mut bvh, 0.5, None);
        bvh.validate(&aabbs, false, false);

        let (distance, precision) = (PlocSearchDistance::Low, SortPrecision::U64);
        let leaves: Vec<_> = (0..100).map(|id| bvh.primitives_to_nodes[id]).collect();
        let mut flags = Vec::new();
        compute_rebuild_path_flags(&bvh, &leaves, &mut flags);
        let mut builder = PlocBuilder::new();
        builder.partial_rebuild(&mut bvh, |id| flags[id], distance, precision, 0);
        bvh.validate(&aabbs, false, false);

        builder.full_rebuild(&mut bvh, distance, precision, 0);
        bvh.validate(&aabbs, false, false);

        // Compare traversal with brute force.
        for seed in 0..100 {
            let query = random_aabb(seed + 5000);
            let mut hits = Vec::new();
            bvh.aabb_traverse(query, |bvh, node_id| {
                let node = &bvh.nodes[node_id as usize];
                for i in node.first_index..node.first_index + node.prim_count {
                    let id = bvh.primitive_indices[i as usize];
                    if aabbs[id as usize].intersects(&query) {
                        hits.push(id);
                    }
                }
                true
            });
            hits.sort_unstable();
            let expected: Vec<_> = (0..aabbs.len() as u32)
                .filter(|id| aabbs[*id as usize].intersects(&query))
                .collect();
            assert_eq!(hits, expected);
        }
    }

    #[test]
    pub fn small_node_size_bvh2d() {
        assert_eq!(size_of::<SmallBvh2Node<Aabb2d>>(), 24);
    }
}
