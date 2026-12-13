# Shared mapping prompt: mapping-basics-v3-colors

The previous system prompt mostly described JSON, collisions and mod syntax.
It did not define cut directions or independent hand flow, did not require a
musical lighting track, and did not explain section-dependent rhythms. Its NJS
instruction (11–16) contradicted the example (18). The Info example also placed
saberColors inside info despite requiring it at the top level.

The revised prompt adds a compact common mapping specification:

- Beats versus seconds, grid coordinates, hand colors and cut directions.
- An audible musical layer, first-beat alignment, rhythm/phrase changes and
  appropriate repetition. No reference-map times or precomputed onsets.
- Forehand/backhand flow for each hand, recovery and readability.
- Ordinary musical lighting, basic event semantics and environment compatibility;
  Chroma and Noodle remain optional.
- Whole-track NPS counting both hands, with local changes and intentional pauses.
- Full-map output; the small JSON examples demonstrate syntax, not content scope.
- Separate model-selected saber and scene RGB pairs, exported into native color
  schemes and per-difficulty SongCore color objects.

Info/difficulty/continuation all use the same shared system prompt, with no
model-specific help. Continuations explicitly maintain hand flow and lighting.
The NJS contradiction and saberColors example are corrected.

The event/cut-direction definitions were checked against BSMG's primary
[beatmap format](https://bsmg.wiki/mapping/map-format/beatmap.html) and
[lightshow format](https://bsmg.wiki/mapping/map-format/lightshow.html). General
flow and lighting advice follows its
[mapping](https://bsmg.wiki/mapping/basic-mapping.html) and
[lighting](https://bsmg.wiki/mapping/basic-lighting.html) guidance.

New common-mode manifests and generation results record `generation_prompt`
with version, system SHA-256 and full-template-file SHA-256. Raw calls retain the
actual conversation. Compare models within one prompt version; compare versions
as a separate experiment. Previous pilots remain evidence of the previous prompt.

## Recorded Luna comparison

Four `mapping-basics-v2` maps were generated with the same metadata, image
payloads and recorded limits as the four original pilots. These form the
prompt-only comparison. Four final `mapping-basics-v3-colors` maps also exercise
the scene palette export and cover discovery fixes. YPM's existing cover had
previously been omitted because its filename did not match the discovery rule;
final YPM receives that image. The final comparison therefore includes an input
fix and is not a pure measurement of prompt effect.

The user's correction removes the explicit Portal 2 / orange-blue metadata hint.
The final four initial requests were checked for that textual hint, empty
metadata notes and the common system hash. The prompt is generic; neither the
generation pipeline nor exporter supplies a track-specific color pair. Both
final YPM maps choose orange and blue from their inputs. This does not establish
recognition of the franchise, nor does declaring a palette prove its use:
YPM SG uses only primary-color light events, while YPM Python uses both colors.

One earlier hint-bearing YPM run is retained but excluded. One no-hint Python
YPM attempt failed with malformed JSON before a map existed, and the retry is
recorded separately. No map was selected by its diagnostic score.

JSON-only comparisons and immutable evidence are at
`.docs/evidence/prompt-comparison/20261008T201031.546578Z/`:
`comparison.json`, `comparison.md`, `final-audit.json`, `system-final.txt`.
The system SHA-256 is
`1172c95634953778b5e7ad7dd334d7bd93bec31f0f6512796b7ad58187ce0cf2`.

Four P3 maps were uploaded to Quest 3S with native V3 difficulty bytes intact;
only upload-copy Info metadata was adapted. Device file hashes and preservation
of the old maps/archives were checked. Transfer evidence is
`.docs/evidence/headset-luna-new/20261008T201045.824228Z/transfer.json`.
No game refresh, visible-light check or new headset playtest was performed.

Missing instructions remain a plausible contributor, not a proven explanation.
Final same-hand rapid return candidates decrease, but periodic patterns remain
at 93–100% and BB SG still has no authored lighting. Blind playtests and matched
repetitions are needed before claiming overall improvement, using the revised
diagnostic contract rather than the legacy proxy as the success criterion.
