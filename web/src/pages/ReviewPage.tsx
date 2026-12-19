import {
  Alert,
  Badge,
  Box,
  Button,
  Grid,
  Group,
  Kbd,
  Paper,
  Popover,
  Progress,
  ScrollArea,
  SegmentedControl,
  SimpleGrid,
  Skeleton,
  Stack,
  Switch,
  Table,
  Text,
  Title,
  UnstyledButton,
  VisuallyHidden,
} from "@mantine/core";
import { useLocalStorage } from "@mantine/hooks";
import { notifications } from "@mantine/notifications";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useEffect, useRef, useState } from "react";
import { useParams, useSearchParams } from "react-router";

import { api } from "../api/client";
import { VideoPlayer, type VideoHandle } from "../components/VideoPlayer";
import { useShortcuts } from "../hooks/useShortcuts";
import { scrollIntoList } from "../lib/dom";
import {
  CALL_HINTS,
  callLabel,
  FILTERS,
  isFilter,
  mixUps,
  nextAfterDecision,
  rallyStatus,
  reviewable,
  step,
  toReview,
  type Filter,
  type RallyEntry,
  type RallyList,
  type RallyStatus,
} from "../lib/review";
import { formatClock } from "../lib/volley";

const STATUS_COLOR: Record<RallyStatus, string> = {
  unreviewable: "transparent",
  "to-review": "var(--mantine-color-gray-5)",
  agreed: "var(--mantine-color-green-6)",
  changed: "var(--mantine-color-orange-6)",
};
const STATUS_TEXT: Record<RallyStatus, string> = {
  unreviewable: "no winner known",
  "to-review": "to review",
  agreed: "model right",
  changed: "changed",
};
const RATES = ["0.5", "1", "1.5", "2"];
const AFTER_END_SEC = 0.5;

type Change = { rallyId: string; previous: string | null };

function Counter({ data }: { data: RallyList }) {
  const { reviewed, total, agreed } = data.agreement;
  const share = reviewed ? ` (${Math.round((100 * agreed) / reviewed)}%)` : "";
  const mistakes = mixUps(data.agreement);
  return (
    <Paper withBorder px="sm" py={8}>
      <Group justify="space-between" gap="xs" wrap="nowrap">
        <Text size="sm">
          Reviewed <b>{reviewed}</b> of {total}
        </Text>
        {mistakes.length > 0 && (
          <Popover position="bottom-end" withArrow shadow="md">
            <Popover.Target>
              <Button size="compact-xs" variant="subtle">
                Mistakes
              </Button>
            </Popover.Target>
            <Popover.Dropdown>
              <Table fz="sm" verticalSpacing={2} aria-label="Model's mistakes">
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>Model said</Table.Th>
                    <Table.Th>Reviewed as</Table.Th>
                    <Table.Th ta="right">Rallies</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {mistakes.map(([model, call, count]) => (
                    <Table.Tr key={`${model}-${call}`}>
                      <Table.Td>{callLabel(model)}</Table.Td>
                      <Table.Td>{callLabel(call)}</Table.Td>
                      <Table.Td ta="right" ff="monospace">
                        {count}
                      </Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Popover.Dropdown>
          </Popover>
        )}
      </Group>
      <Text size="sm" mb={6} aria-label="Model agreement">
        Model right <b>{agreed}</b> of {reviewed}
        {share}
      </Text>
      <Progress value={total ? (100 * reviewed) / total : 0} aria-label="Reviewed rallies" size="xs" />
    </Paper>
  );
}

function RallyItem({ rally, selected, onSelect }: { rally: RallyEntry; selected: boolean; onSelect: () => void }) {
  const status = rallyStatus(rally);
  const text = rally.reviewed ? callLabel(rally.call) : rally.model_call ? callLabel(rally.model_call) : "No winner known";
  return (
    <UnstyledButton
      onClick={onSelect}
      data-rally-id={rally.id}
      aria-current={selected ? "true" : undefined}
      aria-label={`Set ${rally.set}, rally ${rally.number}, ${rally.score.home}–${rally.score.away}: ${text}, ${STATUS_TEXT[status]}`}
      w="100%"
      px="xs"
      py={4}
      style={{
        borderRadius: "var(--mantine-radius-sm)",
        background: selected ? "var(--mantine-primary-color-light)" : undefined,
        opacity: status === "unreviewable" ? 0.55 : 1,
      }}
    >
      <Group gap="xs" wrap="nowrap">
        <Box
          w={10}
          h={10}
          style={{
            borderRadius: "50%",
            flex: "none",
            background: STATUS_COLOR[status],
            border: status === "to-review" ? "2px solid var(--mantine-color-gray-5)" : undefined,
            backgroundClip: status === "to-review" ? "content-box" : undefined,
            ...(status === "to-review" ? { background: "transparent" } : {}),
          }}
        />
        <Text ff="monospace" size="sm" w={48}>
          {rally.score.home}–{rally.score.away}
        </Text>
        <Text size="sm" truncate fs={rally.reviewed ? undefined : "italic"} c={rally.reviewed ? undefined : "dimmed"}>
          {text}
        </Text>
      </Group>
    </UnstyledButton>
  );
}

const KEYS: [string, string][] = [
  ["1–9", "pick a call"],
  ["Enter", "accept the model's call"],
  ["N / P", "next / previous rally"],
  ["U", "undo the last decision"],
  ["Backspace", "clear this rally's review"],
  ["Space", "play or pause"],
  ["R", "replay the clip"],
  ["W", "watch the whole rally"],
  ["L", "loop on or off"],
  ["← / →", "3 s back / forward"],
];

export function ReviewPage() {
  const { matchId = "" } = useParams();
  const queryClient = useQueryClient();
  const [params, setParams] = useSearchParams();
  const ralliesQuery = useQuery({ queryKey: ["rallies", matchId], queryFn: () => api.rallies(matchId) });
  const matchQuery = useQuery({ queryKey: ["match", matchId], queryFn: () => api.match(matchId) });
  const [loop, setLoop] = useLocalStorage({ key: "volleyanalytics.review.loop", defaultValue: true });
  const [rate, setRate] = useLocalStorage({ key: "volleyanalytics.review.rate", defaultValue: "1" });
  const [history, setHistory] = useState<Change[]>([]);
  const [announcement, setAnnouncement] = useState("");
  const player = useRef<VideoHandle>(null);
  const panel = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLDivElement>(null);

  const data = ralliesQuery.data;
  const rallies = data?.rallies ?? [];
  const filterParam = params.get("show");
  const filter: Filter = isFilter(filterParam) ? filterParam : "all";
  const found = rallies.findIndex((rally) => rally.id === params.get("rally"));
  const firstToReview = rallies.findIndex(toReview);
  const index = found >= 0 ? found : Math.max(0, firstToReview);
  const rally = rallies[index];

  const select = (k: number, list?: RallyEntry[]) => {
    const target = (list ?? rallies)[k];
    if (!target) return;
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        next.set("rally", target.id);
        return next;
      },
      // At once, not as a transition: the next key press must see the new selection.
      { replace: true, flushSync: true },
    );
  };
  const setFilter = (value: string) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        if (value === "all") next.delete("show");
        else next.set("show", value);
        return next;
      },
      // At once, not as a transition: the next key press must see the new selection.
      { replace: true, flushSync: true },
    );

  const playClip = (from: "clip" | "rally" = "clip") => {
    if (!rally) return;
    const start = from === "clip" ? (rally.clip_start_sec ?? rally.start_sec) : rally.start_sec;
    if (start === null) return;
    player.current?.playClip(start, rally.end_sec === null ? null : rally.end_sec + AFTER_END_SEC);
  };

  // A newly selected rally plays its clip and shows in the list.
  const rallyId = rally?.id;
  useEffect(() => {
    if (!rallyId) return;
    playClip();
    // Scroll the list only (scrollIntoView would scroll the whole page too).
    scrollIntoList(list.current, list.current?.querySelector(`[data-rally-id="${rallyId}"]`));
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only when the rally changes
  }, [rallyId]);

  // Opening the screen puts the keyboard in the review area, so the shortcuts work at
  // once (focus would otherwise stay on the tab that was clicked, which takes Enter).
  const loaded = Boolean(data);
  useEffect(() => {
    if (loaded) panel.current?.focus({ preventScroll: true });
  }, [loaded]);

  const decide = useMutation({
    mutationFn: (change: { rally: RallyEntry; decision: string | null; undo?: boolean }) =>
      api.decide(matchId, change.rally.id, change.decision),
    onSuccess: (answer, { rally: decided, decision, undo }) => {
      queryClient.setQueryData(["rallies", matchId], answer);
      void queryClient.invalidateQueries({ queryKey: ["boxscore", matchId] });
      if (!undo) {
        setHistory((past) => [...past, { rallyId: decided.id, previous: decided.reviewed ? decided.call : null }]);
      }
      const where = `set ${decided.set}, rally ${decided.number}`;
      setAnnouncement(
        undo ? `Undone for ${where}.` : decision ? `Saved ${callLabel(decision)} for ${where}.` : `Cleared ${where}.`,
      );
      const k = answer.rallies.findIndex((candidate) => candidate.id === decided.id);
      if (!undo && decision !== null) select(nextAfterDecision(answer.rallies, k), answer.rallies);
      else select(k, answer.rallies);
      panel.current?.focus({ preventScroll: true });
    },
    onError: (error) => notifications.show({ color: "red", title: "The decision was not saved", message: error.message }),
  });

  const choose = (decision: string | null) => {
    if (!rally || !reviewable(rally) || decide.isPending) return;
    if (decision === null && !rally.reviewed) return;
    decide.mutate({ rally, decision });
  };
  const undo = () => {
    const last = history.at(-1);
    const target = last && rallies.find((candidate) => candidate.id === last.rallyId);
    if (!last || !target || decide.isPending) return;
    setHistory((past) => past.slice(0, -1));
    decide.mutate({ rally: target, decision: last.previous, undo: true });
  };

  const shortcuts: Record<string, () => void> = {
    Enter: () => rally?.model_call && choose(rally.model_call),
    n: () => select(step(rallies, index, 1, filter)),
    p: () => select(step(rallies, index, -1, filter)),
    u: undo,
    Backspace: () => choose(null),
    " ": () => player.current?.toggle(),
    r: () => playClip(),
    w: () => playClip("rally"),
    l: () => setLoop((value) => !value),
    ArrowLeft: () => player.current?.seekBy(-3),
    ArrowRight: () => player.current?.seekBy(3),
  };
  rally?.options.forEach((option, k) => {
    if (k < 9) shortcuts[String(k + 1)] = () => choose(option);
  });
  useShortcuts(shortcuts, Boolean(data));

  if (ralliesQuery.isError) {
    return (
      <Alert color="red" title="The rallies could not be loaded">
        {ralliesQuery.error.message}
      </Alert>
    );
  }
  if (!data) return <Skeleton h={480} />;
  if (!rally) return <Text c="dimmed">This match has no rallies yet.</Text>;

  const ours = data.teams[data.followed_side];
  const theirs = data.teams[data.followed_side === "home" ? "away" : "home"];
  const weWon = rally.winning_side === data.followed_side;
  const counts = Object.fromEntries(
    Object.entries(FILTERS).map(([key, { test }]) => [key, rallies.filter(test).length]),
  );
  const shown = rallies.filter(FILTERS[filter].test);
  const hasVideo = matchQuery.data ? matchQuery.data.video !== null : true;
  const video = matchQuery.data?.video;

  return (
    <Grid gap="md">
      <Grid.Col span={{ base: 12, md: 8 }}>
        <Stack
          gap="sm"
          ref={panel}
          tabIndex={-1}
          role="region"
          aria-label="Rally under review"
          style={{ outline: "none" }}
        >
          <Group justify="space-between" align="flex-end">
            <div>
              <Title order={2} size="h3">
                Set {rally.set} · Rally {rally.number}
              </Title>
              <Text c="dimmed" size="sm">
                {data.teams.home} {rally.score.home}–{rally.score.away} {data.teams.away} · Serve:{" "}
                {rally.serving_side ? data.teams[rally.serving_side] : "unknown"}
              </Text>
            </div>
            <Text size="sm" c="dimmed" ff="monospace">
              {formatClock(rally.start_sec)} – {formatClock(rally.end_sec)}
            </Text>
          </Group>
          {hasVideo ? (
            <VideoPlayer
              ref={player}
              src={api.videoUrl(matchId)}
              label="Match video"
              loop={loop}
              rate={Number(rate)}
              maxHeight="max(260px, calc(100vh - 330px))"
              aspect={video ? video.width / video.height : undefined}
            />
          ) : (
            <Alert color="gray">This match has no video. Decisions still work.</Alert>
          )}
          <Group justify="space-between">
            <Group gap="xs">
              <Button variant="default" size="xs" onClick={() => playClip()}>
                Replay clip <Kbd ml={6}>R</Kbd>
              </Button>
              <Button variant="default" size="xs" onClick={() => playClip("rally")}>
                Whole rally <Kbd ml={6}>W</Kbd>
              </Button>
              <Switch size="sm" label="Loop" checked={loop} onChange={(event) => setLoop(event.currentTarget.checked)} />
            </Group>
            <SegmentedControl
              size="xs"
              aria-label="Playback speed"
              value={rate}
              onChange={setRate}
              data={RATES.map((value) => ({ value, label: `${value}×` }))}
            />
          </Group>

          <Text size="xs" c="dimmed">
            {KEYS.map(([key, action], k) => (
              <Fragment key={key}>
                {k > 0 && " · "}
                <Kbd size="xs">{key}</Kbd> {action}
              </Fragment>
            ))}
            . “Their” play and errors are {theirs}&apos;s.
          </Text>
          <VisuallyHidden aria-live="polite">{announcement}</VisuallyHidden>
        </Stack>
      </Grid.Col>

      <Grid.Col span={{ base: 12, md: 4 }}>
        <Stack gap="sm">
          <Paper withBorder p="sm" aria-label="Decision" component="section">
            {reviewable(rally) ? (
              <>
                <Group justify="space-between" mb="xs" gap="xs">
                  <Title order={3} size="h5">
                    {weWon ? `How did ${ours} win the point?` : `How did ${ours} lose the point?`}
                  </Title>
                  {rally.reviewed ? (
                    <Badge color={rally.call === rally.model_call ? "green" : "orange"} variant="filled">
                      Reviewed: {callLabel(rally.call)}
                    </Badge>
                  ) : (
                    <Badge color="gray" variant="outline">
                      Not reviewed
                    </Badge>
                  )}
                </Group>
                <SimpleGrid cols={{ base: 1, sm: 2, md: 1 }} spacing={6}>
                  {rally.options.map((option, k) => {
                    const chosen = rally.reviewed && rally.call === option;
                    const suggested = rally.model_call === option;
                    return (
                      <Button
                        key={option}
                        variant={chosen ? "filled" : "default"}
                        size="sm"
                        justify="space-between"
                        leftSection={<Kbd>{k + 1}</Kbd>}
                        rightSection={
                          suggested ? (
                            <Badge size="xs" variant="outline" style={{ borderStyle: "dashed" }}>
                              Model
                            </Badge>
                          ) : (
                            <span />
                          )
                        }
                        onClick={() => choose(option)}
                        disabled={decide.isPending}
                        title={CALL_HINTS[option]}
                        aria-pressed={chosen}
                        aria-keyshortcuts={k < 9 ? String(k + 1) : undefined}
                      >
                        {callLabel(option)}
                      </Button>
                    );
                  })}
                </SimpleGrid>
                <Group mt="xs" gap={6}>
                  <Button
                    size="xs"
                    onClick={() => rally.model_call && choose(rally.model_call)}
                    disabled={!rally.model_call || decide.isPending}
                    aria-keyshortcuts="Enter"
                  >
                    Accept model&apos;s call <Kbd ml={6}>Enter</Kbd>
                  </Button>
                  <Button size="xs" variant="default" onClick={undo} disabled={!history.length || decide.isPending} aria-keyshortcuts="U">
                    Undo <Kbd ml={6}>U</Kbd>
                  </Button>
                  <Button
                    size="xs"
                    variant="subtle"
                    color="red"
                    onClick={() => choose(null)}
                    disabled={!rally.reviewed || decide.isPending}
                  >
                    Clear review
                  </Button>
                </Group>
                {!rally.model_call && (
                  <Text size="sm" c="dimmed" mt="xs">
                    The model made no call for this rally.
                  </Text>
                )}
              </>
            ) : (
              <Text c="dimmed">No winner is known for this rally, so there is nothing to review.</Text>
            )}
          </Paper>
          <Counter data={data} />
          <SegmentedControl
            fullWidth
            size="xs"
            aria-label="Rallies to show"
            value={filter}
            onChange={setFilter}
            data={Object.entries(FILTERS).map(([value, { label }]) => ({
              value,
              label: `${label} (${counts[value]})`,
            }))}
          />
          <ScrollArea h="max(240px, calc(100vh - 360px))" type="auto" viewportRef={list}>
            <nav aria-label="Rallies">
              {shown.length === 0 && (
                <Text size="sm" c="dimmed" p="xs">
                  {filter === "todo" ? "Every rally is reviewed." : "No rally was changed from the model's call."}
                </Text>
              )}
              {shown.map((item, k) => (
                <Fragment key={item.id}>
                  {(k === 0 || shown[k - 1]?.set !== item.set) && (
                    <Text size="xs" fw={700} c="dimmed" tt="uppercase" px="xs" pt={k ? "sm" : 0} pb={2}>
                      Set {item.set}
                    </Text>
                  )}
                  <RallyItem
                    rally={item}
                    selected={item.id === rally.id}
                    onSelect={() => {
                      select(rallies.indexOf(item));
                      panel.current?.focus({ preventScroll: true });
                    }}
                  />
                </Fragment>
              ))}
            </nav>
          </ScrollArea>
        </Stack>
      </Grid.Col>
    </Grid>
  );
}
