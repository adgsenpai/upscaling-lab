import { dimensions, type Vision } from "./ultravision";
import {
  liveSpare,
  overloaded,
  reduction,
  relieve,
  slowFrames,
  slowSubmission,
  sourceRate,
  windowFrames,
  windowTime,
} from "./vision-budget";

export interface Renderer {
  label: string;
  limit: number;
  draw: (
    video: HTMLVideoElement,
    width: number,
    height: number,
    mediaTime?: number,
    // Drawn instead of the video when given.
    frame?: VideoFrame,
  ) => void | number;
  motion?: {
    target: number;
    paint: (phase: number) => void;
    reset: () => void;
  };
  dispose: () => void;
  onLoss: (lost: () => void) => void;
}

// Measured over about one second of presentation.
export interface Stats {
  updates: number;
  target?: number;
  source?: number;
  width: number;
  height: number;
  dropped: number;
  frames: number;
  submit: number;
  // Live capture only: time from the captured picture to the enhanced one.
  delay?: number;
}

export interface Extras {
  // Null means that the enhanced picture is not on screen.
  stats?: (s: Stats | null) => void;
  // Builds the same renderer without interpolation, on the same canvas.
  still?: () => Renderer;
  // Live capture only: height of the whole player. The browser captures just
  // the part inside the window, and the video element is laid over that part.
  whole?: () => number;
  // Live capture only: the newest captured frame, or null before the first.
  newest?: () => VideoFrame | null | undefined;
}

export function present(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  options: Vision,
  compare: boolean,
  status: (s: string) => void,
  renderer: Renderer,
  { stats, still, whole, newest }: Extras = {},
) {
  let stopped = false,
    callback = 0;
  let animation = 0;
  const resetMotion = () => {
    if (animation) cancelAnimationFrame(animation);
    animation = 0;
    renderer.motion?.reset();
  };
  // Seeks, pauses and hidden tabs must not count against the frame budget.
  const restart = () => {
    count = since = presented = 0;
    strained = false;
    seen = NaN;
    steps = [];
    delays = [];
    stats?.(null);
  };
  const hide = () => {
    resetMotion();
    canvas.hidden = true;
    restart();
  };
  const resize = new ResizeObserver(whole ? refresh : place);
  function place() {
    canvas.style.top = video.offsetTop + "px";
    canvas.style.left = video.offsetLeft + "px";
    canvas.style.width = video.offsetWidth + "px";
    canvas.style.height = video.offsetHeight + "px";
  }
  function stop() {
    if (stopped) return;
    stopped = true;
    hide();
    if (callback) video.cancelVideoFrameCallback(callback);
    resize.disconnect();
    video.removeEventListener("seeking", hide);
    video.removeEventListener("pause", settle);
    video.removeEventListener("ratechange", settle);
    video.removeEventListener("emptied", hide);
    video.removeEventListener("loadeddata", refresh);
    video.removeEventListener("seeked", refresh);
    video.textTracks.removeEventListener("change", refresh);
    document.removeEventListener("visibilitychange", refresh);
    renderer.dispose();
    // A hidden 4K canvas would keep its memory.
    canvas.width = canvas.height = 1;
  }
  function lost() {
    if (!stopped) {
      stop();
      status("Original · graphics unavailable");
    }
  }
  let target = options.height,
    last = "",
    count = 0,
    slow = 0,
    motionOff = false,
    first = true,
    strained = false,
    opened = 0,
    opening = { total: 0, missed: 0 };
  let updates = 0,
    submit = 0,
    since = 0,
    seen = NaN,
    presented = 0,
    steps: number[] = [],
    delays: number[] = [];
  // A captured stream plays in an invisible video, and the browser counts each
  // of its frames as dropped. Count the frames that never reached us instead.
  let total = 0,
    missed = 0;
  const counters = () => {
    if (video.srcObject)
      return { totalVideoFrames: total, droppedVideoFrames: missed };
    return video.getVideoPlaybackQuality();
  };
  const initial = counters();
  let previous = initial;
  const tell = (s: string) => {
    if (last !== s) {
      last = s;
      status(s);
    }
  };
  function submitted(begin: number) {
    const spent = performance.now() - begin;
    updates++;
    submit += spent;
    if (spent > slowSubmission) slow++;
  }
  function measure(width: number, height: number) {
    const now = performance.now();
    if (!since || video.paused) {
      since = video.paused ? 0 : now;
      updates = submit = 0;
      steps = [];
      delays = [];
      return;
    }
    if (!stats || now - since < 1000) return;
    const quality = counters();
    stats({
      updates: (updates * 1000) / (now - since),
      target: renderer.motion?.target,
      source: sourceRate(steps),
      width,
      height,
      dropped: quality.droppedVideoFrames - initial.droppedVideoFrames,
      frames: quality.totalVideoFrames - initial.totalVideoFrames,
      submit: submit / updates,
      delay: delays.length
        ? delays.reduce((a, b) => a + b) / delays.length
        : undefined,
    });
    since = now;
    updates = submit = 0;
    steps = [];
    delays = [];
  }
  function shed(width: number, height: number) {
    const current = counters();
    const load = {
      slow,
      spare: whole && liveSpare,
      frames: Math.max(
        current.totalVideoFrames - previous.totalVideoFrames,
        total - opening.total,
      ),
      // Above normal speed the display skips frames by design. The first
      // window also contains startup. Frames that never reached this renderer
      // show a busy GPU that the browser's own counter does not report.
      dropped:
        first || video.playbackRate > 1
          ? 0
          : Math.max(
              current.droppedVideoFrames - previous.droppedVideoFrames,
              missed - opening.missed,
            ),
    };
    first = false;
    // One bad window can be a hiccup. Reductions last, so wait for a second.
    if (!strained || !overloaded(load)) {
      strained = overloaded(load);
      return;
    }
    strained = false;
    const next = relieve(load, {
      motion: !!renderer.motion && !!still,
      target,
      width,
      height,
      limit: renderer.limit,
    });
    if (next === "motion") {
      resetMotion();
      renderer.dispose();
      renderer = still!();
      renderer.onLoss(lost);
      motionOff = true;
    } else if (next === "original") {
      stop();
      status(
        "Original · frame budget exceeded. Change a setting to try again.",
      );
    } else if (next !== "keep") target = next.target;
  }
  function render(mediaTime?: number) {
    if (animation) cancelAnimationFrame(animation);
    animation = 0;
    if (stopped) return;
    if (
      video.mediaKeys ||
      video.controls ||
      Array.from(video.textTracks).some((t) => t.mode === "showing")
    ) {
      hide();
      tell("Original · native controls, captions or protected playback");
      return;
    }
    if (
      video.readyState < 2 ||
      video.seeking ||
      !video.videoWidth ||
      document.hidden
    ) {
      hide();
      return;
    }
    const captured = newest?.();
    // Around a resize the two can differ for a moment.
    if (
      captured === null ||
      (captured &&
        (captured.displayWidth !== video.videoWidth ||
          captured.displayHeight !== video.videoHeight))
    ) {
      hide();
      return;
    }
    let share = 1;
    if (whole) {
      place();
      share = Math.min(1, video.offsetHeight / whole());
      const expected =
        (video.offsetHeight * video.videoWidth) / video.offsetWidth;
      // After a scroll or resize, older frames still show the former part.
      if (!share || !(Math.abs(expected - video.videoHeight) <= 3)) {
        hide();
        return;
      }
    }
    const begin = performance.now();
    if (!count) {
      previous = counters();
      opening = { total, missed };
      opened = begin;
      slow = 0;
    }
    const [w, h] = dimensions(
      video.videoWidth,
      video.videoHeight,
      target * share,
      renderer.limit,
    );
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const span = renderer.draw(video, w, h, mediaTime, captured);
    const motion = renderer.motion;
    if (motion && span) {
      const step = 1000 / motion.target;
      let lastStep = 1;
      function advance(now: number) {
        if (stopped || !motion || !span || canvas.hidden) return;
        try {
          const current = Math.floor((now - begin + 1) / step) + 1;
          if (current > lastStep) {
            lastStep = current;
            const fraction = Math.min(1, (current * step) / span);
            const start = performance.now();
            motion.paint(fraction);
            submitted(start);
            if (fraction === 1) return;
          }
          animation = requestAnimationFrame(advance);
        } catch {
          lost();
        }
      }
      animation = requestAnimationFrame(advance);
    }
    canvas.hidden = false;
    const note = reduction(
      motionOff,
      target === options.height ? undefined : target,
    );
    tell(
      (compare ? "Left original · right enhanced · " : "Enhanced · ") +
        w +
        " × " +
        h +
        " · " +
        renderer.label +
        (motion ? " · Motion trial · target " + motion.target + " fps" : "") +
        (note && " · " + note),
    );
    submitted(begin);
    measure(w, h);
    // Enough slow frames settle the answer before the window ends. A stalled
    // GPU delivers few callbacks, so time ends the window as well.
    if (
      ++count >= windowFrames ||
      slow > slowFrames ||
      begin - opened >= windowTime
    ) {
      count = 0;
      shed(video.videoWidth, video.videoHeight);
    }
  }
  function refresh() {
    try {
      render();
    } catch {
      lost();
    }
  }
  function settle() {
    restart();
    refresh();
  }
  function tick(_now?: number, frame?: VideoFrameCallbackMetadata) {
    if (frame) {
      if (frame.presentedFrames === presented + 1)
        steps.push(frame.mediaTime - seen);
      const gap = presented ? frame.presentedFrames - presented : 1;
      total += gap;
      missed += Math.max(0, gap - 1);
      presented = frame.presentedFrames;
      seen = frame.mediaTime;
    }
    try {
      render(frame?.mediaTime);
      if (frame?.captureTime !== undefined && !canvas.hidden)
        delays.push(performance.now() - frame.captureTime);
    } catch {
      lost();
    }
    if (!stopped) callback = video.requestVideoFrameCallback(tick);
  }
  try {
    resize.observe(video);
    resize.observe(video.parentElement!);
    place();
    video.addEventListener("seeking", hide);
    video.addEventListener("pause", settle);
    video.addEventListener("ratechange", settle);
    video.addEventListener("emptied", hide);
    // The first frame callback can come before the frame can be read. A paused
    // video sends no second one.
    video.addEventListener("loadeddata", refresh);
    video.addEventListener("seeked", refresh);
    video.textTracks.addEventListener("change", refresh);
    document.addEventListener("visibilitychange", refresh);
    renderer.onLoss(lost);
    tick();
  } catch {
    lost();
  }
  return stop;
}
