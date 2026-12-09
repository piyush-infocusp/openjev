# Previously linked buckets — behaviour when holdings change

Sep 23, 2026 · Live doc: https://claude.ai/code/artifact/af8fdfd2-851a-4954-8f95-612a1bdd36d1

## Summary

When a user opens "link assets" again on an existing goal, the app puts the sliders back where the user left them, valued from the user's **latest assessment**, not from the values on the day they linked. This document lists the cases where holdings or the goal changed between the two visits, and asks business and product to confirm what the app should show in each case.

- **What the app gets:** for each risk bucket (Debt, Large & Mid, Mid, Small, Retirement), the total rupee amount of the assets already linked to this goal. A bucket with Rs 0 is not sent. A goal with nothing linked gets an empty list, and the app uses the default slider positions.
- **Why it can differ from what the user saw:** we store *what* was linked (a fund, a number of units, a % of an FD), not the rupee amount. The rupee amount is recalculated from the latest assessment every time.
- **Safety net:** before anything is saved, the Validate step checks the user's final slider amounts against the goal's bucket limits and the goal target. It does not check the amounts against the holdings (see "How it works today").
- **What we need:** a decision on each open case in "Decisions needed". The most important cases are users who come back after **1 day** and after **1 month**.

## How it works today

The goal stores *what* was linked, never a rupee amount; every visit re-values it from the latest assessment, and Validate checks limits only, not holdings.

| Step | What happens | Data it uses |
| --- | --- | --- |
| 1. Link (first visit) | The user moves the sliders; the app saves the chosen assets on the goal | Latest assessment at that moment |
| 2. What is saved | Per asset: its id, its bucket, and a share: whole account, a number of MF units, or a % of an FD | No rupee amount, no NAV |
| 3. Suggest (every later visit) | Re-values each saved asset and sums it per saved bucket into previously linked buckets | The user's **latest** assessment, not the one used in step 1 |
| 4. Validate (before save) | Checks each bucket's slider amount against the bucket limit (% of goal target) and the total against the goal target | Goal target, risk band, horizon; **not** the holdings |
| 5. Attach (save) | Replaces the goal's saved links with the new selection | Latest assessment |

How a saved asset is re-valued in step 3:

- **MF, whole account:** the fund's full current value.
- **MF, units:** saved units × current NAV. Not capped at the units the user holds now.
- **FD, % of account:** that % of the FD's current value.
- **EPF / VPF, PPF, NPS, savings:** the full current value.
- **Asset not in the latest assessment** (sold, matured, closed): left out without notice. The stale link stays saved on the goal.
- **Bucket:** fixed at link time. An asset's bucket never changes.

The goal itself can change between visits, and each change moves the limits the prefill is checked against:

- **Goal amount:** bucket limits are a % of the goal target, so a lower target lowers every limit.
- **Goal date or other goal parameters:** a shorter horizon moves the goal's risk band toward Debt, which lowers equity limits or blocks equity buckets.
- **User's risk profile:** a new assessment can move the goal's risk band either way.

These changes do not change the prefilled amounts. They change what Validate will accept.

## Decision tree

Two things can change between visits: the user's holdings (asset gone, units sold, linked twice) change the prefilled amount, and the goal (target changed, date changed, risk profile changed) changes the limits. Either can end in a prefill that Validate rejects: over bucket limit, bucket not allowed, or over goal target. Each red box is an open case in the table further down.

```mermaid
flowchart TD
    S[Saved linked asset] --> Q1{In latest<br/>assessment?}
    Q1 -- No --> AG[Asset gone]
    Q1 -- Yes --> Q2{Saved units ≤<br/>units held now?}
    Q2 -- No --> US[Units sold]
    Q2 -- Yes --> Q3{Linked to other<br/>goals over 100%?}
    Q3 -- Yes --> LT[Linked twice]
    Q3 -- No --> P[Prefill per bucket]
    G[Goal changed?<br/>target · date · risk profile] --> L[Today's limits]
    P --> Q4{Bucket allowed<br/>by risk band now?}
    L --> Q4
    Q4 -- No --> BN[Bucket not allowed]
    Q4 -- Yes --> Q5{Prefill ≤<br/>bucket limit?}
    Q5 -- No --> OL[Over bucket limit]
    Q5 -- Yes --> Q6{Total ≤<br/>goal target?}
    Q6 -- No --> OT[Over goal target]
    Q6 -- Yes --> OK[Show prefill;<br/>Validate on save]
    classDef amb fill:#fde2e1,stroke:#c0392b
    class AG,US,LT,BN,OL,OT amb
```

Read the left branch once per saved asset and the goal branch once per visit; they meet at the three limit checks. Only the path that ends in "Show prefill" gives the user exactly the sliders they left.

## When the user comes back

After 1 day the sliders should match what the user left; after 1 month small moves are normal; after 1 year the goal's risk band has often changed and the old split may no longer be allowed.

| Returns after | Priority | Holdings: what has likely changed | Goal: what has likely changed | What the user sees | Cases hit |
| --- | --- | --- | --- | --- | --- |
| 1 day | High | Usually nothing. Changes only if the user re-submitted the assessment or linked the same asset to another goal | Only if the user edited the goal (target, date) or re-did the risk profile | Same amounts as yesterday; after a goal edit, limits may have moved | Asset gone, units sold, linked twice after a re-submit; target / date / risk profile changed after an edit |
| 1 month | High | Market moves; SIPs add units; FD interest; a fund may be sold or switched | Horizon 1 month shorter; the risk band moves only if it was near a boundary | Amounts a little higher or lower; a linked asset may disappear | Asset gone, units sold, linked twice; over bucket limit if a value grew |
| 1 year | Medium | FDs mature; many holdings changed | Horizon 1 year shorter, so the risk band often moves toward Debt; target may be revised | Prefill may sit in a bucket the goal no longer allows, or over the new limit | All cases |

- **1 day — expected rule:** the prefill must equal what the user saved. Any difference is a bug, unless the user changed their assessment.
- **1 month — expected rule:** the prefill follows the value of the same units / same % / same accounts. The user must not be surprised that a number moved with the market.
- **1 year — open question for engineering:** Validate measures the horizon from the goal's last update date, not from today. If the goal was not edited for a year, Validate and Suggest may use different horizons.

## Open cases

Holding changes alter the prefilled amount; goal changes alter the limits; the last three rows are what the user hits when the two no longer fit. The proposed fixes are engineering's suggestion, pending your decision. An asset's bucket never changes, so it is not a case.

| Case | Kind | Example | What happens today | Options | Proposed |
| --- | --- | --- | --- | --- | --- |
| Asset gone | Holding | FD matured; MF fully redeemed | Left out of the prefill without notice; old link stays saved | Leave out silently · Leave out and tell the user · Show at Rs 0 | Leave out and tell the user (needs a small API addition) |
| Units sold | Holding | Linked 100 units, sold 60, holds 40 | Prefill uses 100 units × NAV, more than the user owns | Cap at units held · Show as saved | Cap at units held |
| Linked twice | Holding | Same savings account linked in full to "Wedding" and "Car" | Full value prefilled in both goals | Show as saved · Show only what is left after other goals | Show what is left, and block this at save time (known gap) |
| Target changed | Goal | Target cut from Rs 10 lakh to Rs 6 lakh | Limits drop by 40%; prefill unchanged | Leads to over bucket limit or over goal target | See those rows |
| Date changed | Goal | Target date moved 3 years earlier | Risk band moves toward Debt; equity limits drop or close | Leads to over bucket limit or bucket not allowed | See those rows |
| Risk profile changed | Goal | New assessment: Aggressive → Conservative | Limits and allowed buckets change | Leads to over bucket limit or bucket not allowed | See those rows |
| Over bucket limit | Outcome | Small Cap prefill Rs 24,000; limit now Rs 20,000 | Slider opens over the limit; Validate fails on save with "Too much in Small Cap" | Clamp to limit and tell the user · Show as is, error on open | Clamp and tell the user |
| Bucket not allowed | Outcome | Goal is now Debt only; prefill has Rs 20,000 in Small Cap | Validate fails on save with "wrong bucket" | Drop that bucket and tell the user · Show it with an error | Drop and tell the user |
| Over goal target | Outcome | Prefill totals Rs 8 lakh; target now Rs 6 lakh | Validate fails on save with "exceeds goal target" | Scale down automatically · Show with an error · Ask the user to reduce | Ask the user; the app does not pick which asset to drop |

## What the user sees

Each screen below is the proposed behaviour for one case, drawn as a wireframe on the "Link assets" screen of a Rs 10 lakh "Wedding" goal; message wording is a placeholder for product to finalise.

### Normal return (nothing changed)

The sliders open exactly where the user left them. No message.

```text
┌─ Link assets · Wedding ────────────────────
│ Goal target            Rs 10,00,000
│
│ Debt            Rs 3,00,000   max 4,00,000
│ ██████████████░░░░░
│ Large & Mid     Rs 2,00,000   max 3,00,000
│ █████████████░░░░░░░
│ Small           Rs 50,000     max 1,00,000
│ ██████████░░░░░░░░░░
│
│ Linked to this goal    Rs 5,50,000
│                              [ Save ]
└─────────────────────────────────────────
```

### Asset gone

The FD matured. It drops out of Debt, and a note says why.

```text
┌─ Link assets · Wedding ────────────────────
│ ⓘ HDFC Bank FD (Rs 1,00,000) is no longer
│   in your portfolio. We removed it from
│   this goal.
│
│ Debt            Rs 2,00,000   was 3,00,000
│ ██████████░░░░░░░░░░
└─────────────────────────────────────────
```

### Units sold

The user linked 100 units and now holds 40. The amount is capped at what they hold.

```text
┌─ Link assets · Wedding ───────────────────
│ ⓘ You now hold 40 units of Axis Midcap.
│   We lowered the linked amount to match.
│
│ Mid             Rs 40,000     was 1,00,000
│ ████░░░░░░░░░░░░░░░░
└─────────────────────────────────────────
```

### Linked twice

The savings account is also linked to "Car". Only the free part is prefilled.

```text
┌─ Link assets · Wedding ────────────────────
│ ⓘ Your SBI savings account is also used
│   by your "Car" goal. Rs 50,000 of it is
│   free for this goal.
│
│ Debt            Rs 50,000     was 1,50,000
│ █████░░░░░░░░░░░░░░░
└─────────────────────────────────────────
```

### Over bucket limit

Small Cap grew past its limit (for example after a target cut). The slider opens at the limit, not over it.

```text
┌─ Link assets · Wedding ───────────────────
│ ⓘ Your Small Cap funds are now worth
│   Rs 24,000. This goal can use up to
│   Rs 20,000 from Small Cap.
│
│ Small           Rs 20,000     max 20,000
│ ████████████████████
└─────────────────────────────────────────
```

### Bucket not allowed

The goal date is now close, so the goal takes Debt only. The Small Cap slider is gone and a note says why.

```text
┌─ Link assets · Wedding ────────────────────
│ ⓘ Your goal is less than 2 years away,
│   so it now uses only safer (Debt)
│   assets. We removed Small Cap
│   (Rs 20,000) from this goal.
│
│ Debt            Rs 3,00,000   max 10,00,000
│ ██████░░░░░░░░░░░░░░
└─────────────────────────────────────────
```

### Over goal target

The target was cut from Rs 10 lakh to Rs 6 lakh, but Rs 8 lakh is linked. The user decides what to reduce; Save stays off until they do.

```text
┌─ Link assets · Wedding ───────────────────
│ ⚠ You have linked Rs 8,00,000, but your
│   new target is Rs 6,00,000. Reduce any
│   slider by Rs 2,00,000 to save.
│
│ Linked to this goal    Rs 8,00,000
│ Goal target            Rs 6,00,000
│                     [ Save ] (disabled)
└─────────────────────────────────────────
```

### Goal edit warning

Shown on the "Edit goal" screen when a change to target, date or risk profile will no longer fit the linked assets.

```text
┌─ Edit goal · Wedding ──────────────────────
│ Target          Rs 6,00,000  was 10,00,000
│
│ ⚠ Rs 8,00,000 of your assets are linked
│   to this goal. After this change you
│   will need to unlink Rs 2,00,000.
│
│ [ Cancel ]        [ Save and review links ]
└─────────────────────────────────────────
```

## Decisions needed

Please tick each item or comment on it with your choice; engineering starts once the high-priority items are agreed. Each item points to its screen in "What the user sees".

- [ ] **Normal return (high):** the prefill must equal what the user saved, unless they changed their assessment or the goal. Agree?
- [ ] **Market moves (high):** after 1 month, is it fine that the prefill follows the current value of the same units / % / accounts, with no message?
- [ ] **Units sold (high):** cap the prefill at the units the user holds now, with a note?
- [ ] **Over bucket limit (high):** open the slider at the limit with a note, instead of an error on save?
- [ ] **Over goal target (high):** ask the user to reduce, or scale down automatically?
- [ ] **Asset gone (medium):** tell the user which linked asset is no longer in their portfolio? If yes, product to supply the message text.
- [ ] **Bucket not allowed (medium):** remove that bucket from the prefill and tell the user?
- [ ] **Linked twice (medium):** prefill only what is left after other goals, and block this at save time?
- [ ] **Goal edit warning (medium):** warn on the "Edit goal" screen when the change will no longer fit the linked assets?
- [ ] **Horizon date (engineering):** should Validate measure the goal horizon from today, the same as Suggest?
