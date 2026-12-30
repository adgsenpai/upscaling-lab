/// <reference types="@webgpu/types" />
import type { Renderer } from "./vision-render";
import type { Vision } from "./ultravision";
import { doubles, layer, passes, strengths } from "./vision-upscale";

// Reuse one sampled texture per rendition. Some browsers can copy a video
// frame but cannot bind the decoder surface as an external texture.
const vertex = `
struct Vertex {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
}
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
  let p=vec2f(f32((i<<1u)&2u),f32(i&2u));
  return Vertex(vec4f(p*2.-1.,0.,1.), vec2f(p.x,1.-p.y));
}`;
// The line reconstruction network, one render pass for each layer.
const convolution = (index: number) => {
  const pair = index < passes - 1;
  return `${vertex}
@group(0) @binding(0) var first: texture_2d<f32>;
${index ? "@group(0) @binding(1) var second: texture_2d<f32>;" : ""}
const luma=vec3f(.2126,.7152,.0722);
struct Features {
  @location(0) a: vec4f,
  ${pair ? "@location(1) b: vec4f," : ""}
}
var<private> origin: vec2i;
fn at(group: i32, x: i32, y: i32) -> vec4f {
  let p=clamp(origin+vec2i(x,y),vec2i(0),vec2i(textureDimensions(first))-1);
  ${index ? "if(group==1) {return textureLoad(second,p,0);}" : ""}
  return textureLoad(first,p,0);
}
@fragment fn fragment(in: Vertex) -> Features {
  origin=vec2i(in.pos.xy);
  var p: vec4f;
  var r0: vec4f;
  ${pair ? "var r1: vec4f;" : ""}
${layer(index)}
  return Features(r0${pair ? ",r1" : ""});
}`;
};
// Each texel of the last layer corrects the four pixels that cover it.
const join = `${vertex}
@group(0) @binding(0) var first: texture_2d<f32>;
@group(0) @binding(1) var second: texture_2d<f32>;
@group(0) @binding(2) var linear: sampler;
@group(0) @binding(3) var<uniform> strength: vec4f;
@fragment fn fragment(in: Vertex) -> @location(0) vec4f {
  let p=vec2u(in.pos.xy);
  let base=textureSampleLevel(first,linear,in.uv,0.).rgb;
  let change=textureLoad(second,p/2u,0)[(p.y&1u)*2u+(p.x&1u)]-129./255.;
  return vec4f(clamp(base+change*strength.x,vec3f(0.),vec3f(1.)),1.);
}`;
const shader = `${vertex}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
@group(0) @binding(2) var<uniform> tuning: array<vec4f,2>;
@group(0) @binding(3) var original: texture_2d<f32>;
fn sampleAt(p: vec2f) -> vec3f {
  return textureSampleLevel(source,linear,p,0.).rgb;
}
@fragment fn fragment(in: Vertex) -> @location(0) vec4f {
  let uv=in.uv;
  let settings=tuning[0];
  let controls=tuning[1];
  if(controls.y>0. && uv.x<.5) {
    return vec4f(textureSampleLevel(original,linear,uv,0.).rgb,1.);
  }
  let c=sampleAt(uv);
  let d=1./vec2f(textureDimensions(source));
  let x=vec2f(d.x,0.);
  let y=vec2f(0.,d.y);
  let a=sampleAt(uv+x);
  let b=sampleAt(uv-x);
  let e=sampleAt(uv+y);
  let f=sampleAt(uv-y);
  let lo=min(c,min(min(a,b),min(e,f)));
  let hi=max(c,max(max(a,b),max(e,f)));
  let edge=smoothstep(.04,.22,length(hi-lo));
  var result=clamp(c+(c-(a+b+e+f)*.25)*mix(-settings.y,settings.x,edge),lo,hi);
  let weights=vec3f(.2126,.7152,.0722);
  let gradient=vec2f(dot(a-b,weights),dot(e-f,weights));
  let strength=length(gradient);
  if(settings.w>0. && strength>.06) {
    let tangent=vec2f(-gradient.y,gradient.x)/strength;
    let offset=tangent*d*.75;
    let along=(sampleAt(uv+offset)+sampleAt(uv-offset))*.5;
    let blend=settings.w*abs(2.*tangent.x*tangent.y)*smoothstep(.06,.25,strength);
    result=mix(result,clamp(along,lo,hi),blend*.65);
  }
  if(controls.x>0. && edge<.1) {
    let wide=2.5/vec2f(textureDimensions(original));
    let u=sampleAt(uv+vec2f(wide.x,0.));
    let v=sampleAt(uv-vec2f(wide.x,0.));
    let m=sampleAt(uv+vec2f(0.,wide.y));
    let n=sampleAt(uv-vec2f(0.,wide.y));
    let spread=length(max(max(u,v),max(m,n))-min(min(u,v),min(m,n)));
    let flat=1.-smoothstep(.012,.05,max(spread,length(hi-lo)));
    result=mix(result,clamp((u+v+m+n)*.25,lo,hi),flat*controls.x);
  }
  let luma=dot(result,weights);
  let rgb=clamp(result+(result-luma)*settings.z*.35,vec3f(0.),vec3f(1.));
  // Lift highlights only on an explicitly requested extended-range canvas.
  return vec4f(rgb*(1.+controls.z*.18*smoothstep(.75,1.,luma)),1.);
}`;

export async function webGPU(
  canvas: HTMLCanvasElement,
  options: Vision,
  compare: boolean,
  highlights: boolean,
  signal: AbortSignal,
  performanceGPU: boolean,
): Promise<Renderer> {
  const adapter = await navigator.gpu?.requestAdapter({
    powerPreference: performanceGPU ? "high-performance" : "low-power",
  });
  if (!adapter || signal.aborted) throw Error("No adapter");
  const device = await adapter.requestDevice();
  const context = canvas.getContext("webgpu");
  const display = matchMedia("(dynamic-range: high)");
  let listener: (() => void) | undefined;
  let texture: GPUTexture | undefined;
  let layers: GPUTexture[] = [];
  const strength = strengths(options.detail);
  const dispose = () => {
    if (listener) {
      display.removeEventListener("change", listener);
      device.removeEventListener("uncapturederror", listener);
      listener = undefined;
    }
    texture?.destroy();
    for (const surface of layers) surface.destroy();
    context?.unconfigure();
    device.destroy();
  };
  try {
    if (!context || signal.aborted) throw Error("No canvas");
    let extended = highlights && display.matches;
    let format: GPUTextureFormat = extended
      ? "rgba16float"
      : navigator.gpu.getPreferredCanvasFormat();
    if (extended) {
      context.configure({ device, format, toneMapping: { mode: "extended" } });
      extended = context.getConfiguration?.()?.toneMapping?.mode === "extended";
    }
    if (!extended) {
      format = navigator.gpu.getPreferredCanvasFormat();
      context.configure({ device, format });
    }
    const compile = (code: string, ...formats: GPUTextureFormat[]) => {
      const compiled = device.createShaderModule({ code });
      return device.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module: compiled, entryPoint: "vertex" },
        fragment: {
          module: compiled,
          entryPoint: "fragment",
          targets: formats.map((format) => ({ format })),
        },
      });
    };
    const store = "rgba8unorm";
    const [pipeline, ...network] = await Promise.all([
      compile(shader, format),
      ...(strength.lines
        ? [
            ...Array.from({ length: passes }, (_, i) =>
              compile(
                convolution(i),
                ...(i < passes - 1
                  ? ([store, store] as const)
                  : ([store] as const)),
              ),
            ),
            compile(join, store),
          ]
        : []),
    ]);
    if (signal.aborted) throw Error("Cancelled");
    const sampler = device.createSampler({
      minFilter: "linear",
      magFilter: "linear",
    });
    const tuning = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      tuning,
      0,
      new Float32Array([
        strength.contrast,
        options.smooth / 100,
        options.color / 100,
        options.lines / 100,
        options.deband / 100,
        Number(compare),
        Number(extended),
        0,
      ]),
    );
    const amount = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      amount,
      0,
      new Float32Array([strength.lines, 0, 0, 0]),
    );
    type Step = [GPURenderPipeline, GPUBindGroup, GPUTextureView[]];
    let steps: Step[] = [];
    let rebuilt = false;
    let bind: GPUBindGroup | undefined;
    // Allocate the feature maps, the correction and the doubled picture.
    const arrange = (source: GPUTexture, rebuild: boolean) => {
      for (const surface of layers) surface.destroy();
      layers = [];
      steps = [];
      const create = (scale: number) => {
        const surface = device.createTexture({
          size: [source.width * scale, source.height * scale],
          format: store,
          usage:
            GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        layers.push(surface);
        return surface.createView();
      };
      const group = (
        pipeline: GPURenderPipeline,
        ...resources: GPUBindingResource[]
      ) =>
        device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: resources.map((resource, binding) => ({
            binding,
            resource,
          })),
        });
      const original = source.createView();
      let picture = original;
      if (rebuild) {
        const pairs = [
          [create(1), create(1)],
          [create(1), create(1)],
        ];
        const correction = create(1);
        for (let i = 0; i < passes; i++)
          steps.push([
            network[i],
            group(network[i], ...(i ? pairs[(i + 1) % 2] : [original])),
            i < passes - 1 ? pairs[i % 2] : [correction],
          ]);
        picture = create(2);
        steps.push([
          network[passes],
          group(network[passes], original, correction, sampler, {
            buffer: amount,
          }),
          [picture],
        ]);
      }
      bind = group(pipeline, picture, sampler, { buffer: tuning }, original);
      rebuilt = rebuild;
    };
    let staging: CanvasRenderingContext2D | undefined;
    return {
      limit: device.limits.maxTextureDimension2D,
      label: extended ? "WebGPU · extended highlights" : "WebGPU SDR",
      onLoss(lost) {
        listener = lost;
        void device.lost.then(() => listener?.());
        device.addEventListener("uncapturederror", lost);
        if (extended) display.addEventListener("change", lost);
      },
      dispose,
      draw(video, w, _height, _time, frame) {
        const width = video.videoWidth,
          height = video.videoHeight;
        const rebuild =
          !!network.length &&
          doubles(width, height, w, device.limits.maxTextureDimension2D);
        if (!texture || texture.width !== width || texture.height !== height) {
          texture?.destroy();
          texture = device.createTexture({
            size: [width, height],
            format: "rgba8unorm",
            usage:
              GPUTextureUsage.COPY_DST |
              GPUTextureUsage.TEXTURE_BINDING |
              GPUTextureUsage.RENDER_ATTACHMENT,
          });
          bind = undefined;
        }
        if (!bind || rebuilt !== rebuild) arrange(texture, rebuild);
        if (!staging) {
          try {
            device.queue.copyExternalImageToTexture(
              { source: frame ?? video },
              { texture },
              [width, height],
            );
          } catch (error) {
            // Some adapters cannot import decoder-backed video frames directly.
            if (!(
              error instanceof DOMException && error.name === "OperationError"
            ))
              throw error;
            staging =
              document
                .createElement("canvas")
                .getContext("2d", { alpha: false }) ?? undefined;
            if (!staging) throw error;
          }
        }
        if (staging) {
          const surface = staging.canvas;
          if (surface.width !== width) surface.width = width;
          if (surface.height !== height) surface.height = height;
          staging.drawImage(frame ?? video, 0, 0, width, height);
          device.queue.copyExternalImageToTexture(
            { source: surface },
            { texture },
            [width, height],
          );
        }
        const encoder = device.createCommandEncoder();
        for (const [stage, group, views] of [
          ...steps,
          [pipeline, bind, [context.getCurrentTexture().createView()]] as Step,
        ]) {
          const pass = encoder.beginRenderPass({
            colorAttachments: views.map((view) => ({
              view,
              loadOp: "clear",
              storeOp: "store",
              clearValue: [0, 0, 0, 1],
            })),
          });
          pass.setPipeline(stage);
          pass.setBindGroup(0, group);
          pass.draw(3);
          pass.end();
        }
        device.queue.submit([encoder.finish()]);
      },
    };
  } catch (error) {
    if (!signal.aborted) context?.unconfigure();
    device.destroy();
    throw error;
  }
}
