use std::collections::HashSet;

use crate::common::parse_and_validate;
use crate::gpu_layouts::expected_gpu_layouts;

#[test]
fn shared_gpu_structs_match_rust_abi_layout() {
    let expected = expected_gpu_layouts();
    assert_eq!(expected.len(), 27, "every shared GPU layout is covered");
    let mut verified_structs: HashSet<&str> = HashSet::new();

    for (shader_name, source) in hive_gpu::shaders::ALL {
        let module = parse_and_validate(shader_name, source)
            .unwrap_or_else(|e| panic!("failed to validate {shader_name}:\n{e}"));

        for (_, ty) in module.types.iter() {
            let Some(ty_name) = ty.name.as_deref() else {
                continue;
            };
            let Some(spec) = expected.iter().find(|s| s.wgsl_name == ty_name) else {
                continue;
            };
            let naga::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("{shader_name}: expected `{ty_name}` to be a WGSL struct");
            };

            assert_eq!(
                *span as usize, spec.rust_size,
                "{shader_name}: WGSL struct `{ty_name}` span ({span}) != Rust size_of ({})",
                spec.rust_size
            );
            assert_eq!(
                members.len(),
                spec.fields.len(),
                "{shader_name}: WGSL struct `{ty_name}` member count ({}) != Rust field count ({})",
                members.len(),
                spec.fields.len()
            );

            for (member, (expected_field, expected_offset)) in
                members.iter().zip(spec.fields.iter())
            {
                assert_eq!(
                    member.name.as_deref(),
                    Some(*expected_field),
                    "{shader_name}: WGSL struct `{ty_name}` field name mismatch"
                );
                assert_eq!(
                    member.offset as usize, *expected_offset,
                    "{shader_name}: WGSL struct `{ty_name}.{expected_field}` offset ({}) != Rust offset_of ({expected_offset})",
                    member.offset
                );
            }

            verified_structs.insert(spec.wgsl_name);
        }
    }

    for spec in &expected {
        assert!(
            verified_structs.contains(spec.wgsl_name),
            "expected WGSL struct `{}` was not found in any composed shader",
            spec.wgsl_name
        );
    }
}

#[test]
fn visual_uniforms_gpu_layout_matches_all_wgsl_shaders() {
    use hive_gpu::VisualUniformsGpu;

    let rust_size = std::mem::size_of::<VisualUniformsGpu>();
    assert_eq!(
        rust_size, 144,
        "VisualUniformsGpu must be 9 * 16 = 144 bytes"
    );
    assert_eq!(
        rust_size % 16,
        0,
        "VisualUniformsGpu must be 16-byte aligned"
    );

    let expected_members: [(&str, u32); 9] = [
        (
            "modes",
            std::mem::offset_of!(VisualUniformsGpu, modes) as u32,
        ),
        (
            "select_meta",
            std::mem::offset_of!(VisualUniformsGpu, select_meta) as u32,
        ),
        (
            "range_params",
            std::mem::offset_of!(VisualUniformsGpu, range_params) as u32,
        ),
        (
            "lighting",
            std::mem::offset_of!(VisualUniformsGpu, lighting) as u32,
        ),
        (
            "bg_color",
            std::mem::offset_of!(VisualUniformsGpu, bg_color) as u32,
        ),
        (
            "filter_meta",
            std::mem::offset_of!(VisualUniformsGpu, filter_meta) as u32,
        ),
        (
            "filter_bounds",
            std::mem::offset_of!(VisualUniformsGpu, filter_bounds) as u32,
        ),
        (
            "slab_min",
            std::mem::offset_of!(VisualUniformsGpu, slab_min) as u32,
        ),
        (
            "slab_max",
            std::mem::offset_of!(VisualUniformsGpu, slab_max) as u32,
        ),
    ];

    for shader_name in [
        "impostor_sphere.wgsl",
        "color_and_bonds.wgsl",
        "extract_bonds.wgsl",
        "bonds.wgsl",
    ] {
        let source = hive_gpu::shaders::ALL
            .iter()
            .find(|(name, _)| name == &shader_name)
            .map(|(_, src)| *src)
            .unwrap_or_else(|| panic!("{shader_name} missing from composed shaders"));
        let module = parse_and_validate(shader_name, source)
            .unwrap_or_else(|e| panic!("failed to validate {shader_name}:\n{e}"));
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("VisualUniformsGpu"))
            .unwrap_or_else(|| panic!("{shader_name} missing VisualUniformsGpu"));
        match &ty.inner {
            naga::TypeInner::Struct { members, span } => {
                assert_eq!(
                    *span as usize, rust_size,
                    "{shader_name}: WGSL span ({span}) != Rust size ({rust_size})"
                );
                assert_eq!(
                    members.len(),
                    expected_members.len(),
                    "{shader_name}: member count mismatch"
                );
                for (m, (name, offset)) in members.iter().zip(expected_members.iter()) {
                    assert_eq!(
                        m.name.as_deref(),
                        Some(*name),
                        "{shader_name}: member name mismatch"
                    );
                    assert_eq!(
                        m.offset, *offset,
                        "{shader_name}: member {name} offset mismatch"
                    );
                }
            }
            other => panic!("{shader_name}: expected struct, got {other:?}"),
        }
    }
}
