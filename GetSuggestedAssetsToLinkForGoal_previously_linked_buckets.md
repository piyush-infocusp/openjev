# Proto change: `previously_linked_buckets` in suggest asset response

## Purpose

An existing goal can have linked assets that the user selected before.
The service calculates the amount per bucket of these linked assets.
The service sends these amounts in the new field `previously_linked_buckets`.
The UI can use these amounts to fill the bucket sliders.

## Design

- The field has one entry for each bucket. It does not have one entry for each asset.
- Each entry has a bucket and the total amount (Rs) of the linked assets in that bucket.
- The field has an entry for a bucket only when the amount is more than 0. A bucket with amount 0 is not in the list.
- The field is empty when the goal has no linked assets (for example, a new goal). There is no extra flag.
- The change only adds fields, so it is backward compatible.

## Change 1: `ia_services/goal_investment.proto`

The file adds a field to `SuggestedLinkedAssets`. It uses the `BucketSelection` message that already exists.

```proto
message SuggestedLinkedAssets {
    database.ObjectId assessment_id = 1;
    repeated SuggestedLinkedAsset assets = 2;
    repeated BucketConstraint bucket_constraints = 3;
    repeated BucketIdealAllocation ideal_allocations = 4;
    // For an existing goal: the Rs amount per bucket of the assets the user
    // linked to this goal before, read off `goal.linked_assets`. One entry per
    // bucket, only when its amount is > 0; a bucket with amount 0 is left out.
    // Empty when the goal has no linked assets.
    repeated BucketSelection previously_linked_buckets = 5;
}

// Already exists in this file
message BucketSelection {
    LinkedAssetBucket bucket = 1;
    double amount = 2;  // Rs, the whole bucket
}
```

## Change 2: `backend_services/user/goal/goal_input.proto`

This package did not have `BucketSelection`, so the file adds the same message. Then it adds the same field.

```proto
// One bucket's slider position.
message BucketSelection {
  LinkedAssetBucket bucket = 1;
  double amount = 2;  // Rs, the whole bucket
}

message SuggestedLinkedAssets {
  ObjectId assessment_id = 1;
  repeated SuggestedLinkedAsset assets = 2;
  repeated BucketConstraint bucket_constraints = 3;
  repeated BucketIdealAllocation ideal_allocations = 4;
  // For an existing goal: the Rs amount per bucket of the assets the user
  // linked to this goal before. One entry per bucket, only when its amount
  // is > 0; a bucket with amount 0 is left out. Empty when the goal has no
  // linked assets.
  repeated BucketSelection previously_linked_buckets = 5;
}
```

## Data flow

1. The backend service calls the IA advisory service `GetSuggestedAssetsToLinkForGoal` with `goal` (which has `linked_assets`).
2. The IA advisory service calculates the amount per bucket from `goal.linked_assets` and fills `previously_linked_buckets`.
3. The backend service copies `previously_linked_buckets` into its own response for the client.

## Decisions

1. The change and the per-bucket shape are approved.
2. When the goal has no linked assets, the field is an empty list. There is no extra flag.
3. The field has an entry for a bucket only when the amount is more than 0.

## Open items

1. The ticket ID for the branch name `task/CM-<id>-...`.
2. The scope of the IA advisory and backend services PRs: code that fills the field, or only the proto update.
