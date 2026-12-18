// WGSL -> MSL with an explicit, deterministic buffer binding map:
//   @group(0) @binding(i) -> [[buffer(i)]] for i in 0..=6, sizes buffer -> [[buffer(7)]].
use naga::back::msl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::collections::BTreeMap;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: gpulite-naga-msl in.wgsl out.metal");
        std::process::exit(2);
    }
    let src = std::fs::read_to_string(&args[1]).expect("read wgsl");
    let mut module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
        eprintln!("{}", e.emit_to_string(&src));
        std::process::exit(1);
    });
    naga::compact::compact(&mut module, naga::compact::KeepUnused::No);
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("validate");
    let mut resources = BTreeMap::new();
    for b in 0u32..7 {
        resources.insert(
            naga::ResourceBinding { group: 0, binding: b },
            msl::BindTarget {
                buffer: Some(b as u8),
                texture: None,
                sampler: None,
                external_texture: None,
                mutable: (1..=4).contains(&b),
            },
        );
    }
    let mut per_entry = BTreeMap::new();
    for ep in module.entry_points.iter() {
        per_entry.insert(
            ep.name.clone(),
            msl::EntryPointResources {
                resources: resources.clone(),
                immediates_buffer: None,
                sizes_buffer: Some(7),
            },
        );
    }
    let options = msl::Options {
        lang_version: (2, 3),
        per_entry_point_map: per_entry,
        fake_missing_bindings: false,
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: naga::proc::BoundsCheckPolicy::Unchecked,
            buffer: naga::proc::BoundsCheckPolicy::Unchecked,
            image_load: naga::proc::BoundsCheckPolicy::Unchecked,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        ..Default::default()
    };
    let (text, _) = msl::write_string(&module, &info, &options, &msl::PipelineOptions::default())
        .expect("msl write");
    std::fs::write(&args[2], text).expect("write msl");
}
