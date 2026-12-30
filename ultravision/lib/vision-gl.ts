import { width, height, block, flow, interval } from "./vision-motion";
import type { Renderer } from "./vision-render";
import { type Vision } from "./ultravision";
import { doubles, layer, passes, strengths } from "./vision-upscale";

// The finishing pass samples the rebuilt picture (or the source when it is
// not enlarged). Reduce small variations in flat areas, then sharpen edges
// within the local range to limit ringing.
const vertex = `#version 300 es
out vec2 uv;
void main() {
  vec2 p=vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv=vec2(p.x,1.-p.y);
  gl_Position=vec4(p*2.-1.,0.,1.);
}`;
const fragment = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 pixel;
uniform sampler2D source;
uniform sampler2D original;
uniform vec3 tuning;
uniform vec2 restoration;
uniform bool compare;
#ifdef MOTION
uniform sampler2D earlier;
uniform sampler2D field;
uniform float phase;
#endif
void main() {
  if(compare && uv.x < .5){pixel=vec4(texture(original,uv).rgb,1.);return;}
  vec3 c=texture(source,uv).rgb;
  vec2 d=1./vec2(textureSize(source,0));
  vec3 a=texture(source,uv+vec2(d.x,0.)).rgb;
  vec3 b=texture(source,uv-vec2(d.x,0.)).rgb;
  vec3 e=texture(source,uv+vec2(0.,d.y)).rgb;
  vec3 f=texture(source,uv-vec2(0.,d.y)).rgb;
  vec3 lo=min(c,min(min(a,b),min(e,f)));
  vec3 hi=max(c,max(max(a,b),max(e,f)));
  float edge=smoothstep(.04,.22,length(hi-lo));
  vec3 diff=c-(a+b+e+f)*.25;
  vec3 result=clamp(c+diff*mix(-tuning.y,tuning.x,edge),lo,hi);
  const vec3 weights=vec3(.2126,.7152,.0722);
  // Smooth along diagonal contours. A weak gradient (such as the center
  // of a thin dark line) has no stable direction and must be left alone.
  vec2 gradient=vec2(dot(a-b,weights),dot(e-f,weights));
  float strength=length(gradient);
  if(restoration.x>0. && strength>.06) {
    vec2 tangent=vec2(-gradient.y,gradient.x)/strength;
    float diagonal=abs(2.*tangent.x*tangent.y);
    vec2 offset=tangent*d*.75;
    vec3 along=(texture(source,uv+offset).rgb+texture(source,uv-offset).rgb)*.5;
    float blend=restoration.x*diagonal*smoothstep(.06,.25,strength);
    result=mix(result,clamp(along,lo,hi),blend*.65);
  }
  // Average very similar samples on both sides of a shallow colour step.
  // Refuse the wider filter at outlines and around high-contrast texture.
  if(restoration.y>0. && edge<.1) {
    vec2 wide=2.5/vec2(textureSize(original,0));
    vec2 x=vec2(wide.x,0.);
    vec2 y=vec2(0.,wide.y);
    vec3 u=texture(source,uv+x).rgb, v=texture(source,uv-x).rgb;
    vec3 m=texture(source,uv+y).rgb, n=texture(source,uv-y).rgb;
    float spread=length(max(max(u,v),max(m,n))-min(min(u,v),min(m,n)));
    float flatWeight=1.-smoothstep(.012,.05,max(spread,length(hi-lo)));
    result=mix(result,clamp((u+v+m+n)*.25,lo,hi),flatWeight*restoration.y);
  }
#ifdef MOTION
  if(phase < 1.){
    vec3 motion=texture(field,uv).rgb;
    vec2 delta=(motion.rg*255.-128.)/vec2(${width}.,${height}.);
    vec3 before=texture(earlier, uv+delta*phase).rgb;
    vec3 after=texture(source, uv-delta*(1.-phase)).rgb;
    // Avoid double edges at occlusions and untrustworthy block boundaries.
    float weight=smoothstep(.70,.98,motion.b)*(1.-smoothstep(.08,.28,length(before-after)));
    vec3 intermediate=mix(before,after,phase);
    // Preserve steering of detail and colour in still regions.
    float moving=smoothstep(.1,.65,length(motion.rg*255.-128.));
    result=mix(result,intermediate,weight*moving);
  }
#endif
  float luma=dot(result,weights);
  pixel=vec4(clamp(result+(result-luma)*tuning.z*.35,0.,1.),1.);
}`;
const luma = "const vec3 luma=vec3(.2126,.7152,.0722);";
const convolution = (index: number) => `#version 300 es
precision highp float;
#define vec4f vec4
#define mat4x4f mat4
uniform sampler2D first;
uniform sampler2D second;
uniform vec2 size;
layout(location=0) out vec4 r0;
${index < passes - 1 ? "layout(location=1) out vec4 r1;" : ""}
${luma}
vec4 at(int group,int x,int y) {
${
  index
    ? ""
    : `  // Video can be stored narrower than it is shown. Read by position.
  return texture(first,(gl_FragCoord.xy+vec2(x,y))/size);`
}
  ivec2 p=clamp(ivec2(gl_FragCoord.xy)+ivec2(x,y),ivec2(0),textureSize(first,0)-1);
  return group==0 ? texelFetch(first,p,0) : texelFetch(second,p,0);
}
void main() {
vec4 p;
${layer(index)}
}`;
// Each texel of the last layer corrects the four pixels that cover it.
const join = `#version 300 es
precision highp float;
uniform sampler2D first;
uniform sampler2D second;
uniform vec2 strength;
out vec4 pixel;
void main() {
  ivec2 p=ivec2(gl_FragCoord.xy);
  vec3 base=texture(first,gl_FragCoord.xy/vec2(textureSize(second,0)*2)).rgb;
  float change=texelFetch(second,p>>1,0)[(p.y&1)*2+(p.x&1)]-129./255.;
  pixel=vec4(clamp(base+change*strength.x,0.,1.),1.);
}`;

function link(gl: WebGL2RenderingContext, source: string) {
  const program = gl.createProgram();
  if (!program) throw Error();
  for (const [kind, text] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, source],
  ] as const) {
    const shader = gl.createShader(kind);
    if (!shader) throw Error();
    gl.shaderSource(shader, text);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    throw Error();
  }
  return program;
}

function surface(gl: WebGL2RenderingContext, width = 1, height = 1) {
  const texture = gl.createTexture();
  if (!texture) throw Error();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    gl.RGBA,
    width,
    height,
    0,
    gl.RGBA,
    gl.UNSIGNED_BYTE,
    null,
  );
  for (const key of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
    gl.texParameteri(gl.TEXTURE_2D, key, gl.LINEAR);
  for (const key of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T])
    gl.texParameteri(gl.TEXTURE_2D, key, gl.CLAMP_TO_EDGE);
  return texture;
}

// Run the network on a source texture and return the doubled picture. With
// `keep`, the previous picture also stays available for interpolation.
function rebuilder(
  gl: WebGL2RenderingContext,
  strength: number,
  keep: boolean,
) {
  const programs: WebGLProgram[] = [];
  const buffers: WebGLFramebuffer[] = [];
  let textures: WebGLTexture[] = [];
  let size = "";
  const release = () => {
    for (const texture of textures) gl.deleteTexture(texture);
    for (const buffer of buffers.splice(0)) gl.deleteFramebuffer(buffer);
    textures = [];
    size = "";
  };
  const dispose = () => {
    release();
    for (const program of programs.splice(0)) gl.deleteProgram(program);
  };
  const target = (...outputs: WebGLTexture[]) => {
    const buffer = gl.createFramebuffer();
    if (!buffer) throw Error();
    buffers.push(buffer);
    gl.bindFramebuffer(gl.FRAMEBUFFER, buffer);
    const points = outputs.map((texture, i) => {
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0 + i,
        gl.TEXTURE_2D,
        texture,
        0,
      );
      return gl.COLOR_ATTACHMENT0 + i;
    });
    gl.drawBuffers(points);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
      throw Error("Frame unavailable");
  };
  try {
    for (let i = 0; i <= passes; i++) {
      const program = link(gl, i < passes ? convolution(i) : join);
      programs.push(program);
      gl.useProgram(program);
      gl.uniform1i(gl.getUniformLocation(program, "first"), 0);
      gl.uniform1i(gl.getUniformLocation(program, "second"), 1);
      if (i === passes)
        gl.uniform2f(gl.getUniformLocation(program, "strength"), strength, 0);
    }
  } catch (error) {
    dispose();
    throw error;
  }
  let turn = 0;
  return {
    dispose,
    // Leaves texture unit 0 active and the default framebuffer bound.
    run(source: WebGLTexture, width: number, height: number) {
      gl.activeTexture(gl.TEXTURE0);
      if (size !== width + "x" + height) {
        release();
        // Two pairs of feature maps, the correction, then doubled pictures.
        for (let i = 0; i < 5; i++) textures.push(surface(gl, width, height));
        for (let i = 0; i < (keep ? 2 : 1); i++)
          textures.push(surface(gl, width * 2, height * 2));
        for (let i = 0; i < passes - 1; i++) {
          const pair = (i % 2) * 2;
          target(textures[pair], textures[pair + 1]);
        }
        target(textures[4]);
        for (const texture of textures.slice(5)) target(texture);
        size = width + "x" + height;
      }
      if (keep) turn = 1 - turn;
      const bind = (first: WebGLTexture, second: WebGLTexture) => {
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, second);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, first);
      };
      gl.viewport(0, 0, width, height);
      for (let i = 0; i < passes; i++) {
        const pair = ((i + 1) % 2) * 2;
        gl.useProgram(programs[i]);
        if (!i)
          gl.uniform2f(
            gl.getUniformLocation(programs[0], "size"),
            width,
            height,
          );
        gl.bindFramebuffer(gl.FRAMEBUFFER, buffers[i]);
        if (i) bind(textures[pair], textures[pair + 1]);
        else bind(source, source);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.useProgram(programs[passes]);
      gl.bindFramebuffer(gl.FRAMEBUFFER, buffers[passes + turn]);
      gl.viewport(0, 0, width * 2, height * 2);
      bind(source, textures[4]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return textures[5 + turn];
    },
  };
}

// Lets the browser restore a lost context, so that a later preset change can
// use this canvas again. It outlives the renderer, because a draw can notice
// the loss and dispose the renderer before the browser sends the event.
const restorable = (event: Event) => event.preventDefault();

export function webGL(
  canvas: HTMLCanvasElement,
  options: Vision,
  compare: boolean,
  target = 0,
): Renderer {
  const gl = canvas.getContext("webgl2", {
    alpha: false,
    antialias: false,
    powerPreference: "low-power",
  });
  if (!gl) throw Error("WebGL unavailable");
  canvas.addEventListener("webglcontextlost", restorable);
  // With interpolation, `texture` and `earlier` swap roles for each frame.
  let texture: WebGLTexture | null = null,
    earlier: WebGLTexture | null = null,
    field: WebGLTexture | null = null,
    program: WebGLProgram | null = null,
    network: ReturnType<typeof rebuilder> | undefined;
  const sample = target
    ? document
        .createElement("canvas")
        .getContext("2d", { willReadFrequently: true })
    : null;
  let previous: Uint8ClampedArray | undefined,
    before: WebGLTexture | null = null,
    time = NaN,
    size = "";
  function cleanup() {
    network?.dispose();
    gl!.deleteTexture(earlier);
    gl!.deleteTexture(field);
    gl!.deleteTexture(texture);
    gl!.deleteProgram(program);
  }
  const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
  const strength = strengths(options.detail);
  try {
    texture = surface(gl);
    if (target) {
      if (!sample) throw Error();
      earlier = surface(gl);
      field = surface(gl);
      sample.canvas.width = width;
      sample.canvas.height = height;
    }
    if (strength.lines)
      try {
        network = rebuilder(gl, strength.lines, !!target);
      } catch {
        // Keep the finishing pass on devices that reject the network.
      }
    program = link(
      gl,
      target
        ? fragment.replace("#version 300 es", "#version 300 es\n#define MOTION")
        : fragment,
    );
    gl.useProgram(program);
    gl.uniform3f(
      gl.getUniformLocation(program, "tuning"),
      strength.contrast,
      options.smooth / 100,
      options.color / 100,
    );
    gl.uniform2f(
      gl.getUniformLocation(program, "restoration"),
      options.lines / 100,
      options.deband / 100,
    );
    gl.uniform1i(gl.getUniformLocation(program, "compare"), Number(compare));
    const phase = gl.getUniformLocation(program, "phase");
    gl.uniform1i(gl.getUniformLocation(program, "earlier"), 1);
    gl.uniform1i(gl.getUniformLocation(program, "field"), 2);
    gl.uniform1i(gl.getUniformLocation(program, "original"), 3);
    const bind = (unit: number, value: WebGLTexture | null) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, value);
    };
    const paint = (fraction: number) => {
      gl.uniform1f(phase, fraction);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (gl.getError() !== gl.NO_ERROR) throw Error("Frame unavailable");
    };
    let listener: (() => void) | undefined;
    return {
      label: "WebGL2 SDR",
      limit,
      motion: target
        ? {
            target,
            paint,
            reset() {
              previous = undefined;
              time = NaN;
            },
          }
        : undefined,
      draw(video, w, h, mediaTime, frame) {
        let span = 0;
        const wide = video.videoWidth,
          high = video.videoHeight;
        const rebuild = network && doubles(wide, high, w, limit);
        if (sample && earlier && field) {
          const key = [wide, high, rebuild].join("x");
          const at = mediaTime ?? NaN;
          // A resize releases the pictures drawn at the former size.
          if (size !== key) before = null;
          const gap =
            size === key && video.playbackRate === 1 && !video.paused
              ? interval(time, at, target)
              : 0;
          sample.drawImage(frame ?? video, 0, 0, width, height);
          const current = sample.getImageData(0, 0, width, height).data;
          const vectors = gap && previous ? flow(previous, current) : undefined;
          if (vectors) {
            bind(2, field);
            gl.texImage2D(
              gl.TEXTURE_2D,
              0,
              gl.RGBA,
              width / block,
              height / block,
              0,
              gl.RGBA,
              gl.UNSIGNED_BYTE,
              vectors,
            );
            span = gap;
          }
          size = key;
          time = at;
          previous = current;
          [texture, earlier] = [earlier, texture];
        }
        bind(0, texture);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          frame ?? video,
        );
        const picture =
          rebuild && texture ? network!.run(texture, wide, high) : texture;
        if (target) bind(1, before ?? picture);
        before = rebuild ? picture : texture;
        bind(3, texture);
        bind(0, picture);
        gl.useProgram(program);
        gl.viewport(0, 0, w, h);
        paint(span ? 1000 / (target * span) : 1);
        return span;
      },
      onLoss(lost) {
        listener = lost;
        canvas.addEventListener("webglcontextlost", lost);
      },
      dispose() {
        if (listener) canvas.removeEventListener("webglcontextlost", listener);
        cleanup();
      },
    };
  } catch (error) {
    cleanup();
    throw error;
  }
}
