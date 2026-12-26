//! Item buffers: which triangle each pixel around an eye shows.
use crate::Vec3;
use wgpu::*;

/// Pixels along one face of the cube around an eye.
pub const SIDE: u32 = 2048;
const FACES: usize = 6;
/// Eyes of one submission.
const EYES: usize = 8;

/// The cube's faces: forward and up.
pub const AXES: [(Vec3, Vec3); FACES] =
    [([1., 0., 0.], [0., 0., 1.]), ([0., 1., 0.], [0., 0., 1.]), ([-1., 0., 0.], [0., 0., 1.]), ([0., -1., 0.], [0., 0., 1.]), ([0., 0., 1.], [1., 0., 0.]), ([0., 0., -1.], [1., 0., 0.])];

pub struct Gpu {
    device: Device,
    queue: Queue,
    draw: RenderPipeline,
    count: ComputePipeline,
    mesh: BindGroup,
    eyes: (Buffer, BindGroup),
    counter: BindGroup,
    item: TextureView,
    depth: TextureView,
    counts: Buffer,
    staging: Buffer,
}

/// What to draw for one eye: ranges of faces, and boxes to leave out those
/// beside a view.
pub struct Part {
    pub center: Vec3,
    pub half: Vec3,
    pub faces: std::ops::Range<u32>,
}

impl Gpu {
    /// The street shows both sides of a triangle.
    pub fn new(positions: &[f32], corners: &[u32]) -> Self {
        let instance = Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions { power_preference: PowerPreference::HighPerformance, ..Default::default() })).expect("a GPU");
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).expect("a device");
        let storage = |data: &[u8]| {
            let buffer = device.create_buffer(&BufferDescriptor { label: None, size: data.len() as u64, usage: BufferUsages::STORAGE | BufferUsages::COPY_DST, mapped_at_creation: false });
            for (n, piece) in data.chunks(64 << 20).enumerate() {
                queue.write_buffer(&buffer, (n as u64) * (64 << 20), piece);
                queue.submit([]);
            }
            buffer
        };
        let (positions, corners_buffer) = (storage(bytemuck::cast_slice(positions)), storage(bytemuck::cast_slice(corners)));
        let size = corners.len() as u64 / 3 * 4;
        let counts = device.create_buffer(&BufferDescriptor { label: None, size, usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST, mapped_at_creation: false });
        let staging = device.create_buffer(&BufferDescriptor { label: None, size, usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST, mapped_at_creation: false });
        let target = |format, usage| {
            let size = Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 };
            device
                .create_texture(&TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: usage | TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let item = target(TextureFormat::R32Uint, TextureUsages::TEXTURE_BINDING);
        let depth = target(TextureFormat::Depth32Float, TextureUsages::empty());
        let entry = |binding, visibility, ty| BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let read = |binding| entry(binding, ShaderStages::VERTEX, BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None });
        let group = |entries: &[BindGroupLayoutEntry]| device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: None, entries });
        let mesh_layout = group(&[read(0), read(1)]);
        let eye_layout = group(&[entry(0, ShaderStages::VERTEX, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: BufferSize::new(64) })]);
        let count_layout = group(&[
            entry(0, ShaderStages::COMPUTE, BindingType::Texture { sample_type: TextureSampleType::Uint, view_dimension: TextureViewDimension::D2, multisampled: false }),
            entry(1, ShaderStages::COMPUTE, BindingType::Buffer { ty: BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }),
        ]);
        let bind = |layout: &BindGroupLayout, resources: Vec<BindingResource>| {
            let entries: Vec<BindGroupEntry> = resources.into_iter().enumerate().map(|(n, resource)| BindGroupEntry { binding: n as u32, resource }).collect();
            device.create_bind_group(&BindGroupDescriptor { label: None, layout, entries: &entries })
        };
        let eye_buffer = device.create_buffer(&BufferDescriptor { label: None, size: (EYES * FACES * 256) as u64, usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, mapped_at_creation: false });
        let mesh = bind(&mesh_layout, vec![positions.as_entire_binding(), corners_buffer.as_entire_binding()]);
        let eyes = bind(&eye_layout, vec![BindingResource::Buffer(BufferBinding { buffer: &eye_buffer, offset: 0, size: BufferSize::new(64) })]);
        let counter = bind(&count_layout, vec![BindingResource::TextureView(&item), counts.as_entire_binding()]);
        let pipeline_layout = |layouts: &[&BindGroupLayout]| device.create_pipeline_layout(&PipelineLayoutDescriptor { label: None, bind_group_layouts: layouts, push_constant_ranges: &[] });
        let shader = device.create_shader_module(include_wgsl!("item.wgsl"));
        let draw = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout(&[&mesh_layout, &eye_layout])),
            vertex: VertexState { module: &shader, entry_point: None, compilation_options: Default::default(), buffers: &[] },
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Greater,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(FragmentState { module: &shader, entry_point: None, compilation_options: Default::default(), targets: &[Some(TextureFormat::R32Uint.into())] }),
            multiview: None,
            cache: None,
        });
        let shader = device.create_shader_module(include_wgsl!("count.wgsl"));
        let count = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout(&[&count_layout])),
            module: &shader,
            entry_point: None,
            compilation_options: Default::default(),
            cache: None,
        });
        Self { device, queue, draw, count, mesh, eyes: (eye_buffer, eyes), counter, item, depth, counts, staging }
    }

    /// Pixels of every triangle, summed over views in all directions from `eyes`.
    pub fn look(&self, eyes: &[Vec3], parts: &[Part]) -> Vec<u32> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.counts, 0, None);
        self.queue.submit([encoder.finish()]);
        for eyes in eyes.chunks(EYES) {
            let mut rows = vec![0f32; eyes.len() * FACES * 64];
            for (e, eye) in eyes.iter().enumerate() {
                for (f, &(forward, up)) in AXES.iter().enumerate() {
                    let at = (e * FACES + f) * 64;
                    for (n, v) in [*eye, crate::cross(forward, up), up, forward].iter().enumerate() {
                        rows[at + n * 4..at + n * 4 + 3].copy_from_slice(v);
                    }
                }
            }
            self.queue.write_buffer(&self.eyes.0, 0, bytemuck::cast_slice(&rows));
            for (e, eye) in eyes.iter().enumerate() {
                let mut encoder = self.device.create_command_encoder(&Default::default());
                for (f, &(forward, up)) in AXES.iter().enumerate() {
                    {
                        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                            color_attachments: &[Some(RenderPassColorAttachment {
                                view: &self.item,
                                resolve_target: None,
                                ops: Operations { load: LoadOp::Clear(Color::TRANSPARENT), store: StoreOp::Store },
                            })],
                            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                                view: &self.depth,
                                depth_ops: Some(Operations { load: LoadOp::Clear(0.0), store: StoreOp::Discard }),
                                stencil_ops: None,
                            }),
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.draw);
                        pass.set_bind_group(0, &self.mesh, &[]);
                        pass.set_bind_group(1, &self.eyes.1, &[((e * FACES + f) * 256) as u32]);
                        let right = crate::cross(forward, up);
                        for part in parts {
                            let d = crate::sub(part.center, *eye);
                            let inside = [forward, crate::sub(forward, right), crate::add(forward, right), crate::sub(forward, up), crate::add(forward, up)]
                                .iter()
                                .all(|n| crate::dot(*n, d) >= -(0..3).map(|k| n[k].abs() * part.half[k]).sum::<f32>());
                            if inside {
                                pass.draw(part.faces.start * 3..part.faces.end * 3, 0..1);
                            }
                        }
                    }
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.count);
                    pass.set_bind_group(0, &self.counter, &[]);
                    pass.dispatch_workgroups(SIDE / 16, SIDE / 16, 1);
                }
                self.queue.submit([encoder.finish()]);
            }
            self.device.poll(PollType::Wait).expect("the GPU");
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.staging, 0, self.counts.size());
        self.queue.submit([encoder.finish()]);
        let slice = self.staging.slice(..);
        slice.map_async(MapMode::Read, |r| r.expect("the counts"));
        self.device.poll(PollType::Wait).expect("the GPU");
        let counts = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        self.staging.unmap();
        counts
    }
}
