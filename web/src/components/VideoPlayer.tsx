import { Box } from "@mantine/core";
import { useEffect, useImperativeHandle, useRef, type ReactNode, type Ref } from "react";

export type VideoHandle = {
  /** Play from `start`; at `end` stop (and show `settle`, if given) or start over when looping. */
  playClip: (start: number, end: number | null, settle?: number | null) => void;
  /** Play or pause; `keepClip: false` lets playback run past the clip's end. */
  toggle: (keepClip?: boolean) => void;
  /** Move by `seconds` and keep playing. */
  seekBy: (seconds: number) => void;
  /** Pause and move by `seconds` (a frame, for example). */
  step: (seconds: number) => void;
  video: () => HTMLVideoElement | null;
};

type Props = {
  src: string;
  label: string;
  loop?: boolean;
  rate?: number;
  controls?: boolean;
  muted?: boolean;
  /** Width / height of the picture; the player keeps it, so overlays line up with it. */
  aspect?: number;
  /** CSS height limit, so the controls around the video stay on screen. */
  maxHeight?: string;
  /** Drawn over the picture, in a box of exactly its size (for player boxes). */
  children?: ReactNode;
  ref?: Ref<VideoHandle>;
};

type Clip = { start: number; end: number | null; settle: number | null };

/** The match video with clip playback; the parent drives it through `ref`. */
export function VideoPlayer({
  src,
  label,
  loop = false,
  rate = 1,
  controls = true,
  muted = false,
  aspect = 16 / 9,
  maxHeight = "62vh",
  children,
  ref,
}: Props) {
  const element = useRef<HTMLVideoElement>(null);
  const clip = useRef<Clip | null>(null);
  const loopRef = useRef(loop);
  useEffect(() => {
    loopRef.current = loop;
  });

  useEffect(() => {
    if (element.current) element.current.playbackRate = rate;
  }, [rate]);

  // While playing, check every animation frame whether the clip is over: `timeupdate`
  // fires only about four times a second, which overshoots a short clip.
  useEffect(() => {
    const video = element.current;
    if (!video) return;
    let frame = 0;
    const check = () => {
      const current = clip.current;
      if (current && current.end !== null && video.currentTime >= current.end) {
        if (loopRef.current) {
          video.currentTime = current.start;
        } else {
          video.pause();
          clip.current = null;
          if (current.settle !== null) video.currentTime = current.settle;
        }
      }
      if (!video.paused) frame = requestAnimationFrame(check);
    };
    const start = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(check);
    };
    video.addEventListener("play", start);
    return () => {
      video.removeEventListener("play", start);
      cancelAnimationFrame(frame);
    };
  }, []);

  useImperativeHandle(
    ref,
    () => ({
      playClip(start, end, settle = null) {
        const video = element.current;
        if (!video) return;
        clip.current = { start, end, settle };
        video.currentTime = Math.max(0, start);
        // Browsers refuse to play with sound before the first click or key press.
        video.play().catch(() => {});
      },
      toggle(keepClip = true) {
        const video = element.current;
        if (!video) return;
        if (!video.paused) {
          video.pause();
          return;
        }
        if (!keepClip && clip.current) clip.current = { ...clip.current, end: null };
        video.play().catch(() => {});
      },
      seekBy(seconds) {
        const video = element.current;
        if (video) video.currentTime = Math.max(0, video.currentTime + seconds);
      },
      step(seconds) {
        const video = element.current;
        if (!video) return;
        video.pause();
        clip.current = null;
        video.currentTime = Math.max(0, video.currentTime + seconds);
      },
      video: () => element.current,
    }),
    [],
  );

  return (
    <Box
      pos="relative"
      bg="black"
      mx="auto"
      maw={`calc((${maxHeight}) * ${aspect})`}
      style={{ borderRadius: "var(--mantine-radius-md)", overflow: "hidden" }}
    >
      <video
        ref={element}
        src={src}
        aria-label={label}
        controls={controls}
        muted={muted}
        preload="auto"
        playsInline
        style={{ display: "block", width: "100%", height: "auto", aspectRatio: String(aspect) }}
      />
      {children}
    </Box>
  );
}
