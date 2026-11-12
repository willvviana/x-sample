import { expect, test } from "@playwright/test";

import { canSplit, linkCandidates, linkedWith, type LinkClip } from "../../src/workspace/links";

const clip = (id: string, track: string, start: number, link: string | null = null): LinkClip => ({
  id,
  track_id: track,
  timeline_start: start,
  duration: 100,
  link_id: link,
});

test("linked clips are the others with the same link id", () => {
  const a = clip("a", "t1", 0, "l1");
  const clips = [a, clip("b", "t2", 0, "l1"), clip("c", "t3", 0, "l2")];
  expect(linkedWith(clips, a).map((c) => c.id)).toEqual(["b"]);
  expect(linkedWith(clips, clip("x", "t9", 0))).toEqual([]);
});

test("only unlinked clips on other tracks with the same range are offered for linking", () => {
  const a = clip("a", "t1", 0);
  const clips = [
    a,
    clip("same-track", "t1", 0),
    clip("ok", "t2", 0),
    clip("second-on-t2", "t2", 0),
    clip("offset", "t3", 5),
    clip("linked", "t4", 0, "l1"),
    { ...clip("short", "t5", 0), duration: 50 },
  ];
  expect(linkCandidates(clips, a).map((c) => c.id)).toEqual(["ok"]);
  expect(linkCandidates(clips, clip("z", "t9", 0, "l1"))).toEqual([]);
});

test("a split point must leave two non-empty parts", () => {
  const a = clip("a", "t1", 10);
  expect([10, 11, 109, 110].map((at) => canSplit(a, at))).toEqual([false, true, true, false]);
});
