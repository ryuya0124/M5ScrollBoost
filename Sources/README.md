# App source

`M5ScrollBoost.swift` contains the menu-bar app, display and power checks,
and the Metal workload engine. Build it with the script in the repository root.

## Frame pacing on the 27C2A Pro

Gemini 4 Neon ran these comparisons in Antigravity on an M5 Max with the
27C2A Pro fixed at 160 Hz and the Mac connected to AC power. An independent
Metal helper reproduced the build 102 Gentle workload (4-byte blit, up to
three submissions in flight). The candidate used a 64 KiB blit with one
submission in flight, no added delay, and utility QoS. Off ran without a
Metal workload.

Each result combines three trials per condition. A delayed interval was at
least 9.375 ms, or 1.5 times the 6.25 ms refresh period.

| Workload and timing source | Off | Gentle | 64 KiB candidate |
| --- | ---: | ---: | ---: |
| Metal test window, `CAMetalDrawable.presentedTime` (3 s) | 314 / 1,095 (28.68%) | 221 / 1,211 (18.25%) | 138 / 1,291 (10.69%) |
| Local page in Chrome 158, `Display::FrameDisplayed` (4 s) | 421 / 1,490 (28.26%) | 419 / 1,495 (28.03%) | 413 / 1,505 (27.44%) |
| AppKit text drawing, `CADisplayLink` callbacks (3.4 s) | 170 / 1,444 (11.77%) | 97 / 1,527 (6.35%) | 141 / 1,471 (9.59%) |

The Chrome and AppKit trials interleaved the three workloads. The candidate
reduced helper CPU time from 3.24 s to 1.81 s per 5.4 s Chrome probe, but the
Chrome presentation timings varied across trials without a clear separation.
Gentle had fewer delayed callbacks in the AppKit text test. The candidate's
Metal-window improvement did not carry over consistently, so build 102's
Gentle workload remains the default.

The Chrome Off baseline was higher than in the earlier README test, and
these runs did not reproduce its Chrome Gentle improvement. The comparison
above uses only the interleaved trials from this session.

AppKit callbacks measure scheduling gaps. The two presentation metrics come
from software timestamps. These tests did not measure physical panel output
or power draw.
