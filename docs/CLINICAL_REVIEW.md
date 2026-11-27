# Clinical Review Pack: Skin-Lesion Screening Prototype

**Audience:** a dermatologist reviewing the tool's rules and wording (about 30 minutes).
**Status of everything below:** the red-flag rules, escalation rules, thresholds and user-facing wording were written by an AI-assisted developer (not a clinician) and have **never been clinically reviewed**. Every rationale in this document is the author's *intended* reasoning, marked `UNVERIFIED: clinician to confirm`. Nothing here is a clinical guideline.

Code references are `file:line` relative to the repository root (`skinlesion/...`). Quoted code and text are copied from the source files; if the code changes, line numbers will drift.

How to read the document: Sections 3 and 4 are the decision rules (most important). Section 5 is wording. Section 6 is what users are asked. Section 8 is the sign-off table.

---

## 1. What the tool is and is not

- A **research prototype screening aid**. It looks at one photo and a few multiple-choice answers and produces a risk level of `low`, `elevated` or `high` plus a printable summary a user can show a doctor.
- It is **not a diagnosis**, not a medical device, and **never reassures**. Fixed disclaimer (`skinlesion/config.py:20-23`):
  > "This tool is a research prototype and is NOT a medical device. It cannot diagnose skin cancer. Consult a qualified dermatologist."
- Design principle stated in `ROADMAP.md`: "The tool is a screening aid, never a diagnosis, and never offers reassurance ('not flagged' is not 'safe')."
- Risk can only go **up** when symptoms are added: `final_risk = max(image_risk, symptom_risk)` with `low < elevated < high` (`skinlesion/assistant/fusion.py:1-4, 38-44`). Typed answers can never lower the image result.
- The classifier never sees the symptom answers; symptoms only act through the rules in Section 3.
- Red flags are plain code, not decided by an LLM. (In this version no LLM is wired into the assistant; the questionnaire is a fixed list. See `prompts.py:45-47`.)
- SAFETY.md states: "Symptom-based escalation is a set of conservative rules, not a validated clinical model." **This document exists to start that validation.**

**Note for the reviewer:** SAFETY.md contains a copy of the red-flag rules that is out of date (it lacks the 7th rule and words rules 3 and 4 differently). The code quoted below is authoritative; the stale copy should be corrected after your review.

---

## 2. The seven lesion classes

Class codes and names (`skinlesion/config.py:4-14`), model trained on HAM10000 plus ISIC 2019 images (dermoscopy). The tool maps every image to one of these seven; it has no "other / not a lesion" class.

| Code | Name used in the tool | Counted as "malignant or precancerous" by the risk rule? |
|---|---|---|
| akiec | Actinic keratoses / intraepithelial carcinoma | Yes |
| bcc | Basal cell carcinoma | Yes |
| bkl | Benign keratosis-like lesions | No |
| df | Dermatofibroma | No |
| mel | Melanoma | Yes |
| nv | Melanocytic nevi | No |
| vasc | Vascular lesions | No |

Set definition: `MALIGNANT_OR_PRECANCEROUS = {"mel", "bcc", "akiec"}` (`skinlesion/triage.py:24`).

**Questions for the reviewer**
1. Is the grouping right for a *screening flag* (mel, bcc, akiec in; bkl, df, nv, vasc out)? Is putting akiec in the "high" group appropriate, or should it be a lower tier?
2. The tool has no squamous cell carcinoma class (ROADMAP item 8: it was dropped because it does not map onto HAM10000's classes) and no class for non-neoplastic conditions (rashes, etc.). What should a user see if the lesion is one of these? Today the model will force it into one of the seven.
3. Is the label "Actinic keratoses / intraepithelial carcinoma" acceptable as a user-facing name?

---

## 3. Red-flag and symptom-escalation rules (exactly as coded)

### 3.0 How answers are represented (needed to read the rules)

`PatientIntake` (`skinlesion/assistant/state.py:19-56`). Every field is optional and the user may press "Skip", so a field can be `None`.

- `evolution`: `growing | changing | stable | unknown` (or `None` if skipped)
- `symptoms`: list of `itching | bleeding | pain | none` (or `None`)
- `duration_weeks`: integer. The questionnaire maps chips to numbers (`intake_fallback.py:16-21`): "Less than a month" = 2, "1-3 months" = 8, "3-12 months" = 26, "Over a year" = 60.
- `age_band`: `under_20 | 20_34 | 35_49 | 50_64 | 65_plus`
- `previous_skin_cancer`: `yes | no | unsure`
- `visual_descriptors`: list of `multiple_colours | irregular_border | asymmetric`

**Any single rule firing => the red-flag message is shown and symptom risk becomes `high`** (`fusion.py:24-25`).

### 3.1 The seven red-flag rules (`skinlesion/assistant/red_flags.py:18-62`)

Code as written:

```python
RED_FLAG_RULES = [
    ("Rapid growth or change reported",
     lambda i: i.evolution in ("growing", "changing")),
    ("Bleeding or oozing reported",
     lambda i: i.symptoms is not None and "bleeding" in i.symptoms),
    ("A sore not healed in 4+ weeks",
     lambda i: (i.duration_weeks is not None and i.duration_weeks >= 4
                and i.evolution != "stable")),
    ("New pain reported",
     lambda i: i.symptoms is not None and "pain" in i.symptoms),
    ("Itching with change",
     lambda i: (i.symptoms is not None and "itching" in i.symptoms
                and i.evolution in ("growing", "changing"))),
    ("New lesion after age 50",
     lambda i: (i.age_band in ("50_64", "65_plus")
                and i.duration_weeks is not None and i.duration_weeks <= 12)),
    ("Multiple colours or irregular border described",
     lambda i: bool(i.visual_descriptors
                    and {"multiple_colours", "irregular_border"} & set(i.visual_descriptors))),
]
```

#### Rule R1: "Rapid growth or change reported" (`red_flags.py:19-22`)
- **Condition in plain English:** the user said the lesion is "Growing" or "Changing shape/colour". Note the word "rapid" is in the label but the code applies **no speed or time criterion**; any reported growth or change qualifies.
- **Author's intended rationale:** change over time is a commonly taught warning sign for skin cancer. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Is flagging *any* reported growth or change at "high" appropriate, or should it depend on how long ago the change began or how fast it is? (Possible **too broad**: a lesion that has slowly "changed" over 10 years is treated like a rapidly changing one.)
  2. The label says "Rapid" but the rule does not measure rapidity. Should the label change, or the rule?
  3. How should `unknown` ("Not sure") be treated? Currently it does **not** fire this rule (see also R3, where it does). Is that the right direction?

#### Rule R2: "Bleeding or oozing reported" (`red_flags.py:23-26`)
- **Condition:** the symptom list contains "bleeding". The questionnaire offers only "Bleeding"; the label says "or oozing" but oozing is not asked about separately.
- **Author's intended rationale:** a lesion that bleeds spontaneously or with minimal trauma is commonly considered a concerning feature. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Should bleeding after obvious trauma (scratching, shaving) count? The tool cannot distinguish; is "high" right for all bleeding? (Possible **too broad**.)
  2. Is "oozing" a distinct symptom worth its own question (crusting, weeping)? (Possible **too narrow**: oozing is in the label but not asked.)
  3. How long must bleeding have been present, or how recently, to matter?

#### Rule R3: "A sore not healed in 4+ weeks" (`red_flags.py:27-34`)

> **Update:** the label shown to users was changed to "Present for 4+ weeks and not reported as stable" so that it states what is actually checked. The rule's behaviour is unchanged and still needs your decision.
- **Condition:** the lesion has existed for at least 4 weeks **and** the user did not say it is "stable". As coded, this fires when `evolution` is `growing`, `changing`, `unknown` **or not answered at all (`None`, e.g. Skip)**. It does not ask whether there is a sore, an open wound or an ulcer, and does not look at symptoms.
  - Consequence: with the questionnaire's chips, anyone who answers duration "1-3 months", "3-12 months" or "Over a year" and then answers "Not sure" or skips the evolution question is flagged "high". Only an explicit "Stable" avoids it.
  - SAFETY.md describes an older version ("with pain") that required pain; the current code does not.
- **Author's intended rationale:** a non-healing sore is a commonly taught warning sign. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. The rule does not check for a *sore* at all; it is effectively "present 4+ weeks and not reported stable". Is that acceptable, or far **too broad** (it will fire for most old, ordinary moles when the user is unsure or skips)?
  2. Should `unknown` and a skipped answer be treated as "not stable" (flag) or as "no information" (no flag)? What is the safer clinical default here, given the cost of false alarms?
  3. Is 4 weeks the right threshold for a non-healing lesion, and should it require an ulcer/crust/open-skin description?

#### Rule R4: "New pain reported" (`red_flags.py:35-38`)
- **Condition:** the symptom list contains "pain". The code has no notion of "new"; any pain counts, regardless of duration.
- **Author's intended rationale:** pain or tenderness in a lesion is a feature that warrants evaluation. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Most early melanomas are described as painless, whereas some benign lesions (for example inflamed or traumatised ones) are tender. Is "any pain => high" sensible, or does it mostly produce false alarms? (Possible **too broad**.) `to be verified by the reviewer`
  2. Should "new" be enforced (for example pain together with a recent duration)?
  3. Should pain be treated as lower priority than R1 or R2 (for example "elevated" instead of "high")?

#### Rule R5: "Itching with change" (`red_flags.py:39-46`)
- **Condition:** the symptom list contains "itching" **and** evolution is `growing` or `changing`.
- **Author's intended rationale:** itching combined with change is a concerning combination. `UNVERIFIED: clinician to confirm`
- **Observation:** this rule can **never be the only reason** for a flag, because any case that satisfies it already satisfies R1 (`evolution in ("growing", "changing")`). It is redundant as coded.
- **Questions for the reviewer**
  1. Is itching *alone* (no change) worth any escalation? It currently triggers nothing. (Possible **too narrow**, or correctly ignored as very common and non-specific.)
  2. Given R1 already catches all change, should R5 be removed, or should R1 be narrowed so R5 does real work?

#### Rule R6: "New lesion after age 50" (`red_flags.py:47-54`)
- **Condition:** age band is 50-64 or 65+ **and** the lesion has existed 12 weeks or less. With the questionnaire's chips, "Less than a month" (2) and "1-3 months" (8) both qualify. The code does not ask whether the lesion is "new" in the sense of a new mole versus a long-standing mole the user only just noticed.
  - If age or duration is skipped (`None`), the rule does not fire.
- **Author's intended rationale:** a newly appearing lesion in an older adult is more suspicious than in a younger one. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Is 50 the right age cut-off, and 12 weeks the right "new" cut-off? Is the age band boundary (50-64) appropriate?
  2. "Recently noticed" is not the same as "recently appeared". Does that matter for risk?
  3. Is "high" the right level for this alone, or should it be "elevated" (it is a fairly weak feature by itself)? (Possible **too broad**: many harmless new lesions occur in people over 50, for example seborrhoeic keratoses or cherry angiomas, and these will all be flagged `high`.) `to be verified by the reviewer`

#### Rule R7: "Multiple colours or irregular border described" (`red_flags.py:55-61`)
- **Condition:** `visual_descriptors` contains `multiple_colours` or `irregular_border`. (`asymmetric` is allowed in the data model but is **not** part of this rule.)
- **Important implementation note:** nothing in the shipped fixed questionnaire collects `visual_descriptors` (it is not in `INTAKE_FIELD_ORDER`, `state.py:60-68`, and has no question in `intake_fallback.py:87-119`). In this version **R7 can never fire**. It would only work if a future LLM-based intake extracted those descriptors from free text.
- **Author's intended rationale:** colour variegation and border irregularity are parts of the widely taught ABCDE checklist. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Should these be self-reported by the patient at all, given a layperson's judgement of "irregular" is unreliable? If yes, what wording would you ask?
  2. Why is "asymmetric" excluded? Should it be included? Should "diameter" and "evolving" (the other ABCDE items) be covered, and are the criteria `to be verified by the reviewer`?
  3. Should this rule remain dormant until a validated question exists?

### 3.2 Escalation without a red flag (`skinlesion/assistant/fusion.py:16-35`)

Code as written:

```python
def symptom_risk(red_flags, intake):
    if red_flags:
        return "high"
    level = "low"
    if intake.previous_skin_cancer == "yes":
        level = max_risk(level, "elevated")
    if intake.age_band == "65_plus" and intake.evolution in ("growing", "changing"):
        level = max_risk(level, "elevated")
    return level
```

#### Rule E1: "Any red flag => high" (`fusion.py:24-25`)
- **Condition:** if any of R1-R7 fires, symptom risk is `high` and so the final risk is `high`. All seven rules carry equal weight; there is no scoring or combination.
- **Rationale:** deliberately conservative: any concern raises the level. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Should all seven features be equal, or should some (R4 pain, R6 age) be lower tier than others (R2 bleeding, R1 change)?
  2. A single weak flag produces the same "high" as a strong one. Does that over-alarm and erode trust (alert fatigue)?

#### Rule E2: "Previous skin cancer => at least elevated" (`fusion.py:29-30`)
- **Condition:** the user answered "Previous skin cancer" or "Both". "Unsure" does **not** trigger it.
- **Rationale:** a personal history of skin cancer raises the baseline risk of a new one. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Is "elevated" the right level, and does it matter whether the history was melanoma vs. non-melanoma skin cancer (the tool does not ask)?
  2. Should "Unsure" be treated as "yes" for safety? (Possible **too narrow**.)
  3. The question merges "history of skin cancer" and "high sun exposure" into one chip list (Section 6). Does "High sun exposure" alone deserve any escalation? Today it triggers none. (See the question-design note in Section 6.)

#### Rule E3: "Age 65+ with growing/changing => at least elevated" (`fusion.py:32-33`)
- **Observation:** this rule is **unreachable in effect**. Anyone with `evolution` of `growing` or `changing` already triggers R1, which returns `high` earlier (`fusion.py:24-25`). So E3 never changes the outcome.
- **Rationale (as intended):** older age plus change is more concerning. `UNVERIFIED: clinician to confirm`
- **Questions for the reviewer**
  1. Is age 65+ with a stable lesion deserving of any escalation? (Possible **too narrow**.)
  2. Please advise whether to delete E3 or redefine it into something with an effect.

### 3.3 Cross-cutting questions about "unknown" and missing answers

| Situation | What the code does | Where |
|---|---|---|
| Evolution = "Not sure" (`unknown`) | Fires **R3** if lesion present 4+ weeks; does not fire R1 | `red_flags.py:30-33` |
| Evolution skipped (`None`) | Same as `unknown`: fires **R3** if 4+ weeks | `red_flags.py:30-33` |
| Duration skipped | R3 and R6 cannot fire | `red_flags.py:29-30, 52` |
| Symptoms = "None of these" | Stored as `["none"]`; no symptom rule fires | `intake_fallback.py:34` |
| Symptoms skipped | Same as no symptoms | `red_flags.py:25, 37` |
| Age skipped | R6 and E3 cannot fire | `red_flags.py:50`, `fusion.py:32` |
| History = "Unsure" | No escalation (E2 requires `"yes"`) | `fusion.py:29` |

**Questions for the reviewer**
1. Skipping can both *raise* risk (R3 via missing evolution) and *lower* it (R6 via missing age or duration). Is this inconsistent treatment of missing data acceptable? What should the policy be: treat missing as "worst case", "no information", or ask again?
2. The multi-select symptom question (`intake_fallback.py:30-35, 102`) is matched against a single chip label by `parse_chip_response` (`intake_fallback.py:148-165`), so as coded a user can register only one symptom (for example "Bleeding" or "Pain", not both). Does this matter clinically, given any one symptom is enough to flag?
3. The number of questions asked is capped at 6 turns (`nodes.py:32`) and an unrecognised answer uses up a turn, so some questions may be dropped. Which questions do you consider essential, to ask first?

---

## 4. The image-risk rule and its thresholds

### 4.1 The rule (`skinlesion/triage.py:24-27, 58-77`; duplicated in `skinlesion/assistant/nodes.py:306-316`)

```python
MALIGNANT_OR_PRECANCEROUS = {"mel", "bcc", "akiec"}
LOW_CONFIDENCE = 0.50
HIGH_RISK_MASS = 0.20  # combined probability of the concerning classes
...
concern = sum(raw(p) for p in preds if p["code"] in MALIGNANT_OR_PRECANCEROUS)
top = preds[0]
top_raw = max(raw(p) for p in preds)
if top["code"] in MALIGNANT_OR_PRECANCEROUS or concern >= HIGH_RISK_MASS:
    risk = "high"
elif top_raw < LOW_CONFIDENCE:
    risk = "elevated"
else:
    risk = "low"
```

In plain English:
- **High** if the model's top class is melanoma, basal cell carcinoma or actinic keratosis, **or** if the model's combined (uncalibrated) probability on those three classes is at least **0.20** (20%).
- **Elevated** if neither of the above holds but the model's highest single-class probability is below **0.50** (the model is unsure).
- **Low** otherwise. The user-facing label for `low` is "not flagged" (`webapp/static/test.js:50`); `elevated` is "review advised"; `high` is "see a doctor".

The probabilities used are the raw ensemble probabilities, not the calibrated percentages shown on screen. Author's rationale (`triage.py:60-62`): the flag's measured behaviour holds for the raw definition. The thresholds were chosen by the author and ROADMAP says they are "never tuned on the test sets"; **how they were chosen is not documented in the files reviewed.**
`UNVERIFIED: clinician to confirm` (that the 0.20 and 0.50 operating points are clinically acceptable.)

### 4.2 Measured performance (copied from `webapp/model_card.json`, `ensemble.risk_flag`)

Test set: ISIC 2018 Task 3 test set, 1,511 independent dermoscopy images, described in the card as "never used for training or model selection" (`eval_sets.isic2018`).

| Quantity (field in model_card.json) | Value |
|---|---|
| `risk_flag.melanoma_flagged` (flagged as high) | **0.895** (n_melanoma = 171) |
| `risk_flag.nevus_flagged` (false alarm on ordinary moles) | **0.14** (n_nevus = 908) |
| `risk_flag.any_malignant_flagged` | 0.938 |
| `risk_flag.rule` (text in the card) | "HIGH if the top class is melanoma / basal cell carcinoma / actinic keratosis, or their combined probability is at least 20%" |

Related figures from the same card (for context):
- Melanoma recall of the plain top-class prediction (`ensemble.isic2018.melanoma_recall`): 0.6491.
- `confident_nevus`: n = 765 images were confidently called nevus; 13 of them were melanomas (`share_melanoma` 0.017), which is 0.076 of all melanomas in the set.
- Same-rule results are given only for ISIC 2018; they have not been measured on phone photos or by skin tone (Section 7).

These numbers come from dermoscopy images from a particular set of datasets and say nothing about real-world prevalence; `to be verified by the reviewer` is whether a sensitivity of 0.895 for melanoma with 0.14 false alarms on nevi is acceptable for a consumer screening aid.

**Questions for the reviewer**
1. Roughly 1 in 10 melanomas in the test set (1 - 0.895) is *not* flagged. What is the acceptable miss rate for a tool like this, and is the message shown to users sufficient to convey it (Section 5.5)?
2. 14% of benign nevi are flagged high. In the general public, where most lesions are benign, what burden of false alarms is acceptable?
3. Should the elevated tier (top probability below 0.5) exist as a separate tier, and does "review advised" convey the right action?
4. Is it appropriate that a top-class of akiec or bcc at *any* confidence yields "high", while a melanoma probability of 19% with another class on top yields not high? (A sharp cut-off at 0.20.)
5. The assistant's `vision_node` re-implements this rule instead of calling `triage.py` (SAFETY.md "Known limitations"). Please treat the two as one rule for review; engineering must keep them in sync.

---

## 5. User-facing messages with clinical meaning (for wording review)

For each quote, please mark: Accept / Reword / Remove.

### 5.1 Consent text (`skinlesion/assistant/prompts.py:48-58`)

> **Before we begin**
>
> This tool is a research prototype. It **cannot diagnose** skin cancer and is **not a substitute** for a medical professional.
>
> • Your answers and photo are sent to this app's server and kept in its memory only while you use it. They are not written to disk or logs.
> • The photo is analysed by AI models running on that same server. In this version, nothing you enter is sent to any other service.
> • Your session is deleted automatically when you restart or leave, after about 10 minutes without activity, or after 30 minutes at most.
>
> Do you consent to proceed?

Chips: "I understand, continue" / "No thanks". Wording questions: does it say enough about the risk of a missed cancer *before* the user relies on it? Is "research prototype" clear to a lay user?

### 5.2 The urgent red-flag message (`red_flags.py:65-68`, `prompts.py:63-66`; shown by `nodes.py:184-186`)

> Based on what you've described, we recommend you arrange an in-person dermatology visit soon.

Shown in the chat as:

> ⚠️ Based on what you've described, we recommend you arrange an in-person dermatology visit soon.
>
> Concerns noted:
> • *(each triggered rule label from 3.1, for example "Rapid growth or change reported")*

Wording questions: is "soon" adequate, or should there be a timeframe (the tool does not currently give one, and it is for you to say whether it should)? The rule labels are shown to the user as "Concerns noted"; for example "A sore not healed in 4+ weeks" is displayed even though the user was never asked about a sore (R3). Should the labels be reworded to reflect what was actually answered?

### 5.3 "Not flagged" wording

- UI label for `low` (`webapp/static/test.js:50`): `low: "not flagged"`, `elevated: "review advised"`, `high: "see a doctor"`.
- Caption (`webapp/static/test.js:70`): "... flag: [label]. Not a diagnosis; not reassurance."
- Template explanation for `low` (`skinlesion/triage.py:88-90`):
  > "The model did not flag this as high risk, but it misses some skin cancers, so this is not reassurance. Have any new, changing or worrying spot checked by a clinician."
- Template for `high` (`triage.py:83-85`):
  > "Some probability falls on lesion types that can be malignant or precancerous, so please have this checked by a dermatologist soon."
- Template for `elevated` (`triage.py:86-87`):
  > "The model is not confident in this result; a clinician should review it."
- Closing assistant chat message (`nodes.py:408-412`): "Your screening report is ready. Overall risk level: **Low**." (labels Low / Elevated / High). The printable report header reads "Risk Level: low/elevated/high" (`render.py:247`).
- Limitation line (`prompts.py:75`): "A result that is not flagged is NOT reassurance that the lesion is harmless."

Wording questions: (a) The chat message and printed report use the word "**Low**" risk, while elsewhere the label is "not flagged". Does "Low" risk risk being read as reassurance, even with the disclaimer beside it? (b) Should the `low` tier be renamed throughout (for example "No flag raised")? (c) The template says the tool "misses some skin cancers"; is a numeric miss rate better shown at the point of result?

### 5.4 Class descriptions (`skinlesion/info.py:3-45`)

Shown next to the model's closest match. Quoted in full for wording review; please flag any factual error, and any phrasing that could reassure.

- **akiec: "Actinic Keratoses"**: "Actinic keratosis, also known as solar keratosis, is a precancerous growth that develops on sun-damaged skin. It appears as rough, scaly patches and can progress into squamous cell carcinoma if left untreated."
- **bcc: "Basal Cell Carcinoma"**: "Basal cell carcinoma is the most common skin cancer. It usually appears as a pearly or waxy bump or a flat, scar-like patch on sun-exposed skin. It grows slowly and rarely spreads, but needs treatment to prevent local tissue damage."
- **bkl: "Benign Keratosis-like Lesions"**: "This group includes seborrheic keratoses, solar lentigines and lichen-planus-like keratoses. They are non-cancerous, often waxy or 'stuck-on' looking growths, though they can resemble melanoma and are sometimes biopsied to be sure."
- **df: "Dermatofibroma"**: "A dermatofibroma is a common, harmless firm nodule in the skin, often on the legs, that dimples when pinched. It usually needs no treatment unless it is symptomatic or its appearance changes."
- **mel: "Melanoma"**: "Melanoma is the most serious type of skin cancer. It develops in pigment-producing cells and can spread to other organs. Early detection greatly improves outcomes, so any new, changing, asymmetric or multi-coloured mole should be examined promptly."
- **nv: "Melanocytic Nevi"**: "Melanocytic nevi are common moles. Most are harmless, but it is worth watching for changes in size, shape, colour or symptoms such as itching or bleeding."
- **vasc: "Vascular Lesions"**: "Vascular lesions such as cherry angiomas, angiokeratomas and pyogenic granulomas are growths made of blood vessels. They are usually benign, though bleeding or rapidly growing lesions should be checked."

Wording questions:
1. "harmless" (df, nv), "non-cancerous" (bkl) and "usually benign" (vasc) are reassuring words attached to the model's *closest match*, which is wrong a meaningful share of the time (for example the model card shows melanomas called nevus; `confusion_matrix`, `ensemble.isic2018`). This conflicts with the stated "never reassures" principle. Should these descriptions be removed, shown only for flagged classes, or reworded?
2. The tool's prompts forbid the *assistant LLM* from using words like "benign" and "harmless" (`prompts.py:79-85`), but this fixed text uses them. Is that acceptable?
3. Are the factual statements correct and appropriate for lay readers (bcc "rarely spreads", akiec "can progress ... if left untreated", mel "Early detection greatly improves outcomes")? `to be verified by the reviewer`
4. Should melanoma be described to a lay person at all in a tool that cannot diagnose it?

### 5.5 Printed-report limitations and performance note

Limitations (`prompts.py:69-77`):
> What this tool cannot do:
> • It cannot diagnose any skin condition.
> • It was trained on dermoscopic images and may not perform well on phone photos.
> • It was trained mainly on lighter skin tones and its accuracy on darker skin is unmeasured.
> • A result that is not flagged is NOT reassurance that the lesion is harmless.
> • It cannot replace a dermatologist's clinical judgement.

Performance note (generated from the model card by `webapp/app.py:42-49`; fallback text in `config.py:28-31`). With the current card this reads: "In testing on 1,511 dermoscopy images, this tool did not flag about 10% of melanomas, and flagged about 14% of ordinary moles. A result that is not flagged is not a reassurance."

(The card value 0.895 flagged means 10.5% not flagged; the app computes `round((1 - 0.895) * 100)` and displays the rounded figure. Please say whether the rounding to "about 10%" is acceptable or whether "about 11%" or "roughly 1 in 10" is more honest.)

### 5.6 Intake and image-quality messages (brief)

- After consent: "Thank you. Let's begin with a few questions about your skin concern." / "No problem. If you change your mind, you can start a new session anytime." (`nodes.py:80, 82`)
- Image prompts and rejections (`nodes.py:224, 252, 259, 266, 273`): "Please upload a clear, well-lit photo of your skin concern." / "The image appears blurry. Please retake with a steadier hand and good lighting." / "The image has too much glare or is washed out. Try avoiding direct flash."

### 5.7 General precautions (`skinlesion/info.py:47-54`)

> Regular Skin Checks: "Keep an eye on any moles or skin abnormalities. Report changes to your doctor."
> Sun Protection: "Wear sunscreen, protective clothing, and seek shade to prevent further damage."
> Avoid Tanning Beds: "UV radiation from tanning beds can increase your risk of skin cancer."
> Healthy Lifestyle: "Eat a balanced diet, exercise regularly, and avoid smoking."
> Medical Advice: "Follow your dermatologist's recommendations for treatment and follow-up appointments."
> Stay Informed: "Educate yourself about your condition and treatment options."

Wording questions: "Healthy Lifestyle" is not specific to skin cancer; is the implied benefit supportable? "Stay Informed" and "Medical Advice" refer to "your condition", "treatment" and "your dermatologist's recommendations", which assume a diagnosis the tool says it cannot make. Reword or remove? Is the list complete (for example, self-examination technique, when to seek care sooner)? `to be verified by the reviewer`

---

## 6. Intake questions and answer options

All fixed multiple-choice (`skinlesion/assistant/intake_fallback.py:87-119`). Every question also offers "Skip". Asked in this order (`state.py:60-68`):

| # | Field | Question text | Answer options (label = stored value) |
|---|---|---|---|
| 1 | duration_weeks | "How long have you had this skin concern?" | Less than a month = 2 weeks; 1-3 months = 8; 3-12 months = 26; Over a year = 60 |
| 2 | evolution | "Has it been changing recently?" | Growing = growing; Changing shape/colour = changing; Stable = stable; Not sure = unknown |
| 3 | symptoms (multi-select flagged, see 3.3) | "Are you experiencing any of these?" | Itching; Bleeding; Pain; None of these |
| 4 | anatomy | "Where on your body is it?" | Arm; Leg; Back; Face; Scalp; Hand; Foot; Other |
| 5 | age_band | "What is your age range?" | Under 20; 20-34; 35-49; 50-64; 65+ |
| 6 | previous_skin_cancer (also sets sun_exposure) | "Any history of skin cancer, or high sun exposure?" | Previous skin cancer (history yes); High sun exposure (sun high; history left blank); Both (yes, high); Neither (no, low); Unsure (unsure, moderate) |

Notes for the reviewer:
- The wording "Has it been changing recently?" has a chip "Growing" that is not obviously the answer to "changing recently"; "recently" is undefined, yet R1 flags any yes.
- Question 6 combines two different things (cancer history; sun exposure) in one mutually exclusive list. Choosing "High sun exposure" leaves history blank, which means the question can be re-asked (`next_unanswered_field`, `intake_fallback.py:130-136`), and sun exposure is never used by any rule.
- The anatomy answer is collected and printed on the report but is **not used by any rule**. Is there a location (for example acral, nail, scalp, face, mucosal) that should change the risk? `to be verified by the reviewer`
- No questions about: family history of melanoma, number of moles, skin type or sunburn history, immunosuppression, diameter/size, or whether the lesion is a sore or an ulcer. Which of these would you add?
- Skin type or skin tone is not asked at all.

**Questions for the reviewer**
1. Are the six questions the right ones? Which one would you drop or add?
2. Are the duration bands usable? Note the numeric mapping: "1-3 months" is stored as 8 weeks and "Less than a month" as 2, which is what rules R3 (4+ weeks) and R6 (12 weeks or less) actually test. Should the bands align better with those cut-offs?
3. Is "Not sure" an acceptable answer to give users for evolution, given its effect on R3?

---

## 7. Known gaps (quoted from the repository)

From `skinlesion/assistant/prompts.py:69-77` (shown to every user):
> "It was trained on dermoscopic images and may not perform well on phone photos."
> "It was trained mainly on lighter skin tones and its accuracy on darker skin is unmeasured."

From `ROADMAP.md`:
> "Evaluate on phone photos (PAD-UFES-20; check its licence first) and on skin-tone diversity data | The app's real input is phone photos; fairness is currently unmeasured"
> "Out-of-scope handling (an "other / not one of these" class or an out-of-distribution detector) | Clinical photo datasets are full of rashes and conditions outside our 7 classes; today the app labels anything it sees as one of the seven"
> "Add squamous cell carcinoma as an eighth class (ISIC 2019 has 431 extra images) | Currently dropped because it does not map onto HAM10000's classes"
> "The phone-photo and skin-tone gaps are the real risk and have never been measured here."
> "Report accuracy by Fitzpatrick skin type once any such data is available."

From `SAFETY.md` ("Known limitations"):
> "Symptom-based escalation is a set of conservative rules, not a validated clinical model."
> "Only the fake-chain and questionnaire paths are tested; no live LLM has been run against the assistant ..."

Additional gaps visible from the code (author's observations, not from those files):
- Image checks only test size, flatness, blur and glare (`nodes.py:248-275`). Nothing checks that the image shows a skin lesion at all, so a photo of something else (or a non-lesion rash) will still be given one of the seven class names and a risk level.
- Blur gate: "This is a gate for obviously blurry photos, not a sharpness guarantee" (`nodes.py:36-45`).
- Not tested in children, on mucosal, acral or nail lesions, or on any lesion type outside the seven classes. `to be verified by the reviewer` which of these should be explicitly excluded in the tool's instructions.

**Questions for the reviewer**
1. Should the tool refuse to run on specific body sites or populations (for example children, nails, mucous membranes) until it has been evaluated there?
2. Is the existing limitations text enough for a lay user about phone photos and darker skin tones, or should the result itself be suppressed or caveated more prominently?
3. Given that non-lesion images are labelled as one of seven classes, should "no flag" ever be displayed when the image is out-of-scope?

---

## 8. Sign-off checklist

Verdict key: A = Accept as is; M = Accept with modification (comment required); R = Reject / remove; N = Needs more data.

| # | Item | Reviewer verdict (A / M / R / N) | Comments |
|---|---|---|---|
| 1 | Positioning: screening aid, not diagnosis, never reassures (Section 1) | | |
| 2 | Seven-class grouping and the "malignant or precancerous" set (Section 2) | | |
| 3 | R1 Rapid growth or change (any reported change => high) | | |
| 4 | R2 Bleeding or oozing | | |
| 5 | R3 "Sore not healed in 4+ weeks" (includes unknown / skipped evolution) | | |
| 6 | R4 New pain (no "new" check) | | |
| 7 | R5 Itching with change (redundant with R1) | | |
| 8 | R6 New lesion after age 50 (age 50+, 12 weeks or less) | | |
| 9 | R7 Multiple colours / irregular border (currently cannot fire) | | |
| 10 | E1 Any red flag => high (equal weighting) | | |
| 11 | E2 Previous skin cancer => at least elevated ("Unsure" ignored) | | |
| 12 | E3 Age 65+ with change => at least elevated (no effect as coded) | | |
| 13 | Handling of "Not sure" and skipped answers (Section 3.3) | | |
| 14 | Image-risk rule: 0.20 combined malignant-class mass | | |
| 15 | Image-risk rule: 0.50 confidence for the elevated tier | | |
| 16 | Measured performance acceptable: melanoma flagged 0.895, nevus flagged 0.14 (Section 4.2) | | |
| 17 | Consent text (5.1) | | |
| 18 | Urgent red-flag message and "Concerns noted" labels (5.2) | | |
| 19 | "Not flagged" / "Low" risk wording (5.3) | | |
| 20 | Class descriptions in info.py (5.4), including reassuring words | | |
| 21 | Limitations and performance note (5.5) | | |
| 22 | General precautions (5.7) | | |
| 23 | Intake questions and answer options (Section 6) | | |
| 24 | Questions you would add (family history, size, skin type, site, etc.) | | |
| 25 | Known gaps adequately disclosed (Section 7) | | |
| 26 | Populations / sites to exclude explicitly | | |
| 27 | Overall: suitable for further (non-public) evaluation as is / after changes / not suitable | | |

**Reviewer name and credentials:** ______________________  **Date:** ______________

**Declaration of any conflicts of interest:** ______________________

*This review covers the rules and wording only. It is not a clinical validation of the model's accuracy, which has been measured only on dermoscopy datasets (Section 4.2).*
