import { Box } from "@mantine/core";
import { useEffect, useImperativeHandle, useRef, type ReactNode, type Ref } from "react";

export type VideoHandle = {
  /** Play from `start`; at `end` stop, or start over when looping. */
  playClip: (start: number, end: number | null) => void;
  /** Show the frame at `time`, paused. */
  showFrame: (time: number) => void;
  toggle: () => void;
  seekBy: (seconds: number) => void;
  video: () => HTMLVideoElement | null;
};

type Props = {
  src: string;
  label: string;
  loop?: boolean;
  rate?: number;
  /** Drawn over the picture, in a box of the video's size (for player boxes). */
  children?: ReactNode;
  onTimeUpdate?: (seconds: number) => void;
  /** CSS height limit, so the controls around the video stay on screen. */
  maxHeight?: string;
  ref?: Ref<VideoHandle>;
};

/** The match video with clip playback; the parent drives it through `ref`. */
export function VideoPlayer({
  src,
  label,
  loop = false,
  rate = 1,
  children,
  onTimeUpdate,
  maxHeight = "62vh",
  ref,
}: Props) {
  const element = useRef<HTMLVideoElement>(null);
  const clip = useRef<{ start: number; end: number | null } | null>(null);
  const loopRef = useRef(loop);
  const onTime = useRef(onTimeUpdate);
  useEffect(() => {
    loopRef.current = loop;
    onTime.current = onTimeUpdate;
  });

  useEffect(() => {
    if (element.current) element.current.playbackRate = rate;
  }, [rate]);

  useImperativeHandle(
    ref,
    () => ({
      playClip(start, end) {
        const video = element.current;
        if (!video) return;
        clip.current = { start, end };
        video.currentTime = Math.max(0, start);
        // Browsers refuse to play with sound before the first click or key press.
        video.play().catch(() => {});
      },
      showFrame(time) {
        const video = element.current;
        if (!video) return;
        clip.current = null;
        video.pause();
        video.currentTime = Math.max(0, time);
      },
      toggle() {
        const video = element.current;
        if (!video) return;
        if (video.paused) video.play().catch(() => {});
        else video.pause();
      },
      seekBy(seconds) {
        const video = element.current;
        if (video) video.currentTime = Math.max(0, video.currentTime + seconds);
      },
      video: () => element.current,
    }),
    [],
  );

  const onTimeUpdateEvent = () => {
    const video = element.current;
    if (!video) return;
    onTime.current?.(video.currentTime);
    const current = clip.current;
    if (!current || current.end === null || video.currentTime < current.end) return;
    if (loopRef.current) {
      video.currentTime = current.start;
    } else {
      video.pause();
      clip.current = null;
    }
  };

  return (
    <Box pos="relative" bg="black" style={{ borderRadius: "var(--mantine-radius-md)", overflow: "hidden" }}>
      <video
        ref={element}
        src={src}
        aria-label={label}
        controls
        preload="auto"
        playsInline
        onTimeUpdate={onTimeUpdateEvent}
        onSeeked={() => element.current && onTime.current?.(element.current.currentTime)}
        style={{ display: "block", width: "100%", maxHeight, objectFit: "contain" }}
      />
      {children}
    </Box>
  );
}
