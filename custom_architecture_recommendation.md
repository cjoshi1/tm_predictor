# Custom Forecasting Architecture Recommendation

## Main architecture: Feature tokenization with a shared causal temporal transformer

Use **separate historical and future feature sets, a feature tokenizer with attention within each time step, and one shared causal temporal transformer**. Within-step feature attention models interactions among fields before the temporal transformer models relationships across timestamps.

Historical inputs contain known features, observed unknown features, and past targets. Future inputs contain only known future features; permanently unknown future fields are omitted before tokenization. Tokenize static fields individually and broadcast their tokens into every timestamp’s feature transformer, alongside dynamic tokens. There is no separate static MLP or compressed static context vector.

There are two token levels:

- **Feature tokens:** one token per included static or dynamic feature at a single timestamp, used for interactions between numerical and categorical fields at that timestamp.
- **Temporal tokens:** one updated summary-token representation per timestamp, used by the shared causal transformer to learn relationships across time.

The model predicts the entire forecast horizon in one forward pass. **Prediction at horizon `h` may use future promo values only through horizon `h`.** Actual future targets enter only the loss. The tokenizer enhancement is a design choice to evaluate, not a claim of measured accuracy improvement.

## 1. End-to-end architecture

```mermaid
flowchart TD
    S["Static categorical and numerical fields"] --> SC["Static feature tokens: B × F_s × d_f; broadcast over time"]
    P["History: known fields + observed unknown fields + past targets"] --> PT["Feature tokenizer: B × P × F_p × d_f"]
    F["Future: known fields only"] --> FT["Feature tokenizer: B × H × F_f × d_f"]
    SC --> PM["Full feature self-attention; extract updated summary token"]
    SC --> FM["Full feature self-attention; extract updated summary token"]
    PT --> PM
    FT --> FM
    PM --> J["Concatenate summary outputs directly along time; add position + phase embeddings"]
    FM --> J
    J --> T["Shared temporal transformer: causal mask in every layer"]
    T --> O["Prediction head on future positions: B × H × K"]
```

Here, `B` is batch size, `P` is history length, `H` is forecast horizon, `F_p` and `F_f` are the historical and future dynamic feature counts, `d_f` is feature-token width, `D` is temporal-token width, and `K` is the number of targets. `F_s` is the static feature count. Each feature-transformer input contains `1 + F_s + F_p` historical or `1 + F_s + F_f` future tokens, including one summary token.

Set `D = d_f = hidden_size`, using one positive-integer model hyperparameter `hidden_size` with default `32`. Do not expose independent feature and temporal widths. All token embeddings, summary tokens, position/phase embeddings, attention layers, and output-head input dimensions derive from this setting. The width must be divisible by the attention head count in each stage. Persist it in model configuration and permit tuning it for new training runs.

Use the same tokenizer parameters for a field appearing in both periods, and share the feature-attention module across the two paths. Feed the extracted summary outputs directly into the temporal sequence, with **no post-feature-transformer linear projection or MLP**. Different feature counts are supported because summary extraction produces the same width `d_f = D` on both paths, without adding future target placeholders.

## 2. Feature schema and input contract

| Feature group | Historical path | Future path |
|---|---|---|
| Static: store ID, region, store size | Tokenized once, broadcast into each historical step | Same initial static tokens broadcast into each future step |
| Known dynamic: weekday, scheduled promo, planned price | Values at each historical step | Values known at the forecast origin for each future step |
| Unknown dynamic: actual sales, actual temperature, observed stock status | Observations available at the forecast origin | Omitted |
| Target labels | Past target is included once as a historical feature | Actual future target is stored separately for the loss |

“Known” means available at the forecast origin, not simply present in a retrospective dataframe. A weather forecast available at the origin can be a known covariate; realized future weather cannot. Enforce the same input contract during training and inference.

Follow the single-DataFrame contract in [Implementation Plan §4.1](IMPLEMENTATION_PLAN.md#41-single-dataframe-chronological-split). Overlapping windows share one value per group, timestamp and field. The caller must ensure it was available at every origin using it as a future-known input. For example, a January 8 revision to a January 10 promotion would leak information into a January 7 forecast. Supply a plan already available to all those origins or omit the field from future-known inputs. The adapter and causal mask cannot verify publication dates or recover earlier plans.

Maintain a schema containing each field's name, type, role, feature ID, scaler or vocabulary, and missing-value policy. Select columns by this schema before any learned processing. Historical and future tensors may have different column orders, but a field must retain the same identity and transformation in both paths. Include each past target exactly once.

**Integer target conversion.** Before PF dataset construction for training, validation, prediction and evaluation, `TMPredictor` validates declared continuous KPIs and automatically converts integer target columns to `float64` in the working DataFrame. This keeps integer sales counts on the continuous forecasting path when PF selects a normalizer automatically. Preserve business units and existing missing-value and prediction-placeholder rules. Leave group IDs and categorical fields unchanged. This conversion requires no user setting and does not change the model’s `float32` numerical tensor contract.

The shared pipeline follows [Implementation Plan §4.2](IMPLEMENTATION_PLAN.md#42-shared-calendar-aware-time_idx-c-e3). Require a timestamp column and explicit frequency. Map timezone-naive period starts to integer steps from one saved origin across all groups. Equal timestamps share an index. Sort within each series, preserve gaps and reject duplicate group/time keys. Reuse the saved mapping to recover forecast dates after loading.

Follow [Implementation Plan §4.1](IMPLEMENTATION_PLAN.md#41-single-dataframe-chronological-split). Split one DataFrame at a shared cutoff across all groups before fitting preprocessing. Specify either the first validation forecast date or a fraction of the shared calendar grid, including gaps. For fractions, the shared pipeline uses decimal arithmetic and rounds the validation step count down as defined in §4.1. PF builds rolling validation windows from the full frame so earlier observations remain available as history. Only observations before the boundary enter the initial training partition. Fit scalers, GroupNormalizer statistics, and category mappings on the training rows retained under §4.1 of the implementation plan after the v1 preparation in §3.5, excluding inference placeholders. This may include training observations later than an individual training window's forecast origin; no per-window or expanding-prefix scaler fitting is required. Freeze fitted preprocessing for validation, test, and inference. Held-out labels, held-out unknown covariates, and inference placeholders must not contribute to fitted statistics. The preprocessing leakage boundary is the training/held-out split, while per-window causal restrictions govern the forward computation conditional on fixed model parameters and preprocessing. Training windows are not out-of-sample backtests. For historical backtesting, fit each model/preprocessing bundle only on its designated training period preceding the evaluated origins. An explicitly configured train-plus-validation refit makes that combined period the new training partition; test data remains excluded.

## 3. Feature tokenizer and within-step interaction

### 3.1 Numerical feature tokens

For numerical feature `f` at time `t`, map its scaled scalar value to a vector:

```text
z[t, f] = x_scaled[t, f] * w_f + e_f

w_f: learned vector of width d_f for feature f
e_f: learned feature-identity/bias vector of width d_f
```

Implement each field with its own `nn.Linear(1, hidden_size)`. Its weight supplies `w_f` and its bias supplies `e_f` exactly once. This lets sales, price, and temperature use distinct representations even when their scaled values are equal. Use the same parameters and numerical transformation wherever the same field appears. Do not scale tensors again if the dataset has already transformed them.

### 3.2 Categorical feature tokens

Before PF encoding, the shared pipeline follows [Implementation Plan §4.3](IMPLEMENTATION_PLAN.md#43-missing-data-categorical--target-injection-rules). Detect nulls with pandas before string conversion. Reject missing group keys, genuine `"nan"` categories and string-conversion collisions. Convert nonmissing feature values to strings and map `None`, `np.nan` and `pd.NA` to PF’s reserved `"nan"` representation. PF’s `NaNLabelEncoder(add_nan=True)` assigns ID 0 to missing and unseen values. Only encoded IDs reach the tokenizer. This applies to optional group embedding copies and leaves series identity separate.

For categorical feature `f`:

```text
z[t, f] = E_f[category_id[t, f]] + e_f

E_f: feature-specific embedding table with output width d_f
```

Use PF’s `MultiEmbedding` with a separate table per categorical field. Explicitly set every width to `hidden_size` (default 32). Keep vocabulary sizes field-specific and omit automatic width selection and extra alignment projections. Share a known field's table between history and future. In v1, an unseen category (a value absent from the fitted vocabulary) and an unavailable category (a missing value) share the same reserved encoding and embedding within each selected categorical field. Future unknown fields are excluded before tokenization.

All numerical and categorical tokens have width `d_f`, so a feature-attention block can mix both types together. Their identities come from their feature-specific parameters and `e_f`, not from an arbitrary ordering of columns. Per-feature numerical projections and categorical embeddings have precedent in [FT-Transformer](https://arxiv.org/html/2106.11959v5); their use here inside each timestamp is the proposed forecasting adaptation.

### 3.3 Static feature tokens — no separate MLP

Use the numerical and categorical tokenization rules above for static fields too, with feature-specific parameters and identity vectors. Compute initial static tokens once per sample as `[B,F_s,d_f]`, then broadcast them to `[B,T,F_s,d_f]` for each historical or future path. These tokens enter the same feature transformer as that timestamp's dynamic tokens. Do not concatenate static embeddings into an MLP, produce a static context vector, or add a static projection to the summary token.

Only static fields available at the forecast origin belong here. Explicit exceptions for upstream generated metadata are frozen training-derived target centers/scales and the configured encoder-length feature (constant under fixed `P`). Do not disguise current-window historical summaries or future schedules as static inputs. Static fields must occur once per timestamp's feature sequence, not also in the dynamic lists. Require finite static numerical inputs and apply the shared PF category policy.

With no static fields, use `[B,0,d_f]`; no default context vector is needed. Broadcast the initial static embeddings, not transformer-updated static states. Each timestamp processes its own copy independently, so updated static states cannot carry information between timestamps. Keep the standard feedforward sublayers inside each transformer layer; removing the separate static MLP does not remove those sublayers.

### 3.4 Full feature self-attention and summary-token extraction

Create one learned summary token, shared across timestamps and both paths. At each timestamp form this sequence in fixed schema order:

```text
[SUMMARY, static numerical tokens, static categorical tokens,
          dynamic numerical tokens, dynamic categorical tokens]
```

Apply the feature-transformer stack with full self-attention: every token, including the summary token, can attend to every permitted token at that timestamp. There is no causal mask across features. After the stack and final LayerNorm, extract position zero as the unified timestamp representation.

**“Pooling” in this document means extracting this transformer-updated summary token (CLS-token pooling). It is not mean pooling, a standalone linear weighted sum of feature embeddings, or flattening and projecting all feature outputs.** Feature interactions occur inside the transformer before extraction. The extracted vector already has temporal width `d_f = D = hidden_size` and passes directly to temporal sequence assembly. There is no learned projection between summary extraction and the temporal backbone.

```text
dynamic tokens:            [B, T, F, d_f]
broadcast static tokens:  [B, T, F_s, d_f]
with summary token:       [B, T, 1 + F_s + F, d_f]
reshape for attention:    [B * T, 1 + F_s + F, d_f]
feature transformer:      full self-attention within each timestamp
extract output[:, 0, :]:  [B * T, d_f]
reshape summary outputs:  [B, T, d_f]
```

Run separately for history (`T=P`, `F=F_p`) and future (`T=H`, `F=F_f`) with shared feature-transformer weights. Do not flatten time and features into a single attention sequence. Future feature attention can combine store size, promo, weekday, and planned price at its own step; actual future sales is absent.

If both static and dynamic feature lists are empty, the learned summary token alone provides a defined input. Position and phase embeddings added later distinguish forecast steps. The extracted summary still compresses feature information into one vector, so its capacity must be validated; attention weights alone are not causal feature importance.

### 3.5 Missing values and padding

**V1 data preparation.** After sorting by the complete group key and time, use pandas `groupby(group_ids)[history_cols].ffill()` on historical-only numerical covariates in existing rows before PF preprocessing. Carry values forward only from earlier observations in the same series. Reject unresolved leading gaps and nonfinite inputs. Never backfill or use future observations. Require actual target cells and future-known inputs to be present in existing rows, except for prediction-only target placeholders.

PF fills internal timestamp gaps under §6.2. The wrapper supplies finite future target and unknown-covariate placeholders only for dataset compatibility (§6). The adapter excludes those fields before future tokenization. Prepared inputs carry no availability flags.

V1 has no learned missing vectors, separate unavailable-category IDs or feature padding. Defer those missing-value mechanisms to §9. Retain the temporal causal mask in every layer. Variable-length temporal padding remains deferred. Require `lags=None` (§6.2).

## 4. Temporal sequence assembly and single-pass forecasting

Use pooled representations directly at their shared feature/temporal width:

```text
past_tokens   = past_pooled                       # [B, P, D], D = d_f
future_tokens = future_pooled                     # [B, H, D], D = d_f
tokens        = concatenate_along_time(past_tokens, future_tokens)
                                                   # [B, P + H, D]
tokens        = tokens + position_embedding + phase_embedding
```

Position embeddings distinguish timestamps; phase embeddings distinguish history from forecast positions. Calendar fields can remain ordinary known feature tokens. Start with fixed `P` and `H` so position alignment is explicit.

Run the joined sequence through one shared temporal transformer, applying a strict causal attention mask in **every** temporal layer. Apply the prediction head independently to the final `H` hidden states. For point forecasts, its output is `[B, H, K]`; quantile or distributional forecasts require corresponding output parameters and losses.

Illustrative forward flow, with modules initialized once in the model constructor:

```text
past_features   = tokenize(history_schema, selected_history)
future_features = tokenize(known_future_schema, selected_future)
static_tokens   = tokenize_static(static_schema, static_fields)  # [B, F_s, d_f]

past_pooled   = feature_mixer_with_summary(past_features, static_tokens)
future_pooled = feature_mixer_with_summary(future_features, static_tokens)

sequence = concat_time(past_pooled, future_pooled)
sequence += position_embeddings + phase_embeddings

for layer in temporal_layers:
    sequence = layer(sequence, causal_mask, sequence_padding_mask)

predictions = head(final_norm(sequence[:, P:P + H]))
```

This is an architectural sketch, not executable model code. The slice assumes fixed-length windows, and `sequence_padding_mask` is `None` in the initial implementation. A future enhancement would follow TFT’s configurable minimum and maximum encoder and prediction lengths. Allow both lengths to vary during training and rolling validation. For prediction and evaluation, allow variable history while requiring the full configured horizon H. V1 retains fixed P and H throughout. The future implementation must preserve per-sample chronology, mask padding, select the correct forecast positions, and exclude padded labels from losses and metrics.

**Causal attention does not require sequential generation.** Every future input token can be constructed before inference, so all horizons are predicted in a single pass. Later positions can use earlier hidden states without feeding earlier target predictions back into the input. Future labels remain separate from this computation, and predictions and labels must use matching units when computing loss.

## 5. Causality contract

For temporal query position `i`, allow keys `j <= i` and block `j > i`. The diagonal is permitted because a future token contains that step's known features, not its actual target.

| Prediction/query | Valid historical keys | Future 1 | Future 2 | Future 3 |
|---|---|---|---|---|
| Horizon 1 | Allowed | Allowed | Blocked | Blocked |
| Horizon 2 | Allowed | Allowed | Allowed | Blocked |
| Horizon 3 | Allowed | Allowed | Allowed | Allowed |

Conditional on fixed fitted preprocessing and model parameters, historical queries also attend only to their own and earlier historical positions. This attention restriction does not impose prefix-only fitting of training-partition normalization statistics. Horizon 2 can therefore combine `promo_1`, `promo_2`, and historical sales, but cannot use `promo_3` directly or through another hidden state.

With PyTorch `TransformerEncoderLayer`, supply an upper-triangular boolean `src_mask` with `True` above the diagonal. Construct it for length `P + H` and pass it to each layer. Despite the class name, causal self-attention supplies the required temporal behavior without a separate cross-attention decoder. See the [layer API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.TransformerEncoderLayer.html) and [attention-mask conventions](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html). Recheck boolean semantics if changing attention APIs.

Preserve this restriction outside temporal attention:

- Tokenize, mix features, pool, and predict independently per timestamp.
- Do not summarize the complete future promo schedule into static tokens or an earlier step's derived features.
- Do not use bidirectional temporal convolutions or normalization over future time positions. Use frozen preprocessing and normalization over token channels.
- Exclude future unknown values before any feature processing. A temporal mask cannot hide a target already embedded in the current token.

Feature availability and permission to attend remain separate: all future promos may be available at the origin, while the temporal mask still restricts each output to its allowed prefix.

## 6. PyTorch Forecasting integration

Reuse `TimeSeriesDataSet` for windowing, grouping, preprocessing, and batching. Its [implementation](https://pytorch-forecasting.readthedocs.io/en/stable/_modules/pytorch_forecasting/data/timeseries/_timeseries.html) provides the batch fields used by the adapter:

1. Resolve continuous indices through `dataset.reals` and categorical indices through `dataset.flat_categoricals`; reject grouped categorical variables in the initial implementation.
2. Select historical fields from `x["encoder_cont"]` and `x["encoder_cat"]`; select **only known future fields** from `x["decoder_cont"]` and `x["decoder_cat"]`.
3. Extract static fields from a valid historical position. Keep them out of the dynamic token lists.
4. Keep `y[0]` and optional weights `y[1]` separate from model inputs. Retain `target_scale` and sequence lengths where needed.
5. Reuse fitted preprocessing with `TimeSeriesDataSet.from_dataset()`. Do not rescale already transformed inputs. Continuous labels are unscaled; align predictions and labels using the matching target transformation.

Required future dataframe columns may still need finite, transformation-compatible dummy values. `TMPredictor.predict()` owns this minimal preparation before dataset construction and before blanket NaN checks: fill unavailable future unknown numerical fields from valid historical values and categorical fields from valid historical categories, while preserving actual historical observations. Required historical and future-known inputs remain validated; reject model-incompatible covariates before filling. Reuse upstream fitted preprocessing, windowing, and encoder/decoder field metadata. The adapter excludes unknown columns before future tokenization: those fields have no future tokens, placeholder embeddings, or learned missing representations. Dataframe dummies must not affect preprocessing statistics or derived features used by the model. This compatibility preparation is not general missing-data imputation and does not require caller-invented future observations. Test successful inference with absent future unknown values and prediction invariance to alternative valid placeholders.

The adapter passes only finite numerical values and valid encoded categorical IDs. PF-filled and pandas-filled inputs follow the same tokenizer path as observed values.

### 6.1 Configurable dataset-generated features

See [Implementation Plan §4.6](IMPLEMENTATION_PLAN.md#46-dataset-configuration-reference--pf-180) for the full PF 1.8.0 dataset-constructor settings/defaults reference and a separate table of custom-model policies. In particular, both upstream and this architecture default `add_target_scales` to `False`; callers may enable it for a new training run.

These are `TimeSeriesDataSet` settings chosen when configuring a new training run. The recommended defaults are:

```python
add_target_scales=False
add_relative_time_idx=False
add_encoder_length=False
```

All three may be overridden with `True` or `False` for a new training run. These are defaults, not mandatory combinations: do not reject a supported override or silently discard an enabled generated feature. Keep the settings fixed during a run and persist them with dataset parameters and the model schema; reuse them for validation, inference, and checkpoint loading. Changing the input schema of an existing trained model requires a compatible new training run.

| Setting | Handling when enabled | Reason for default |
|---|---|---|
| `add_target_scales` | Include PF-generated `<target>_center` and `<target>_scale` once each as ordinary static numerical tokens, for every continuous target | Disabled by default to match PF; callers can enable explicit series level and variability inputs |
| `add_relative_time_idx` | Include the generated field as an ordinary known numerical feature in both history and future | Disabled by default because fixed-window learned positions already distinguish steps relative to the origin |
| `add_encoder_length` | Include the generated field once as an ordinary static numerical token | Disabled by default because history length is constant with fixed `P` |

Build the schema from the constructed dataset's metadata, including enabled generated fields; do not rely only on caller-supplied column lists. Reuse PF's generated values and fitted feature transformations without scaling them again. Frozen target-normalizer statistics and any scalers for their generated features are fitted on training data only. Keep `x["target_scale"]` separately for inverse output transformation regardless of whether scale tokens are enabled. Without scale tokens, inverse normalization still restores the series' magnitude; enabling them lets the network also condition normalized predictions on level and variability, with any accuracy benefit subject to evaluation. Disabling all generated static fields must retain support for a genuinely empty static schema.

Validate generated-field membership, identity, and uniqueness for enabled and disabled settings, including multi-target scale fields. Test all boolean setting combinations at the adapter/schema boundary, plus persistence of overridden settings and prediction equivalence after loading. An enabled encoder-length feature does not enable variable-length support.

### 6.2 Window eligibility and partial coverage

`TMPredictor` owns coverage reporting for training, validation, prediction, and evaluation. Reuse PF's dataset index and metadata for eligibility rather than implementing a second windowing engine. For insufficient-window coverage, raise a clear operation-level error only when no eligible windows remain. When some windows are eligible, continue with them and expose a structured report identifying included/excluded groups and, where applicable, requested origins/windows and exclusion reasons. Do not fail solely because some groups are too short. Other invalid-input and unsupported-configuration errors remain unchanged.

**Custom history length.** Require `lags=None` (omission is equivalent). The historical sequence already contains past targets and covariates. With `max_lag=0`, each window requires only `P = max_encoder_length` history steps plus `H = max_prediction_length` forecast steps. For example, `P=7` and `H=3` use seven history steps and three forecast steps, with no extra lag context. Set `supports_lags=False` in the registry. Reject configured lags before construction and check supplied datasets and checkpoint settings.

Fixed-length windows need `P` history steps and `H` forecast steps. Count back H grid steps from each group’s supplied final forecast timestamp to determine its origin. Prediction requires all H future rows and required known inputs before preparing placeholders. Reject missing forecast dates by group. Evaluation allows PF to forward-fill internal gaps in eligible windows, including covariates and labels. Keep actuals separate from prediction placeholders. Neither operation extrapolates beyond the supplied endpoint. Account for split boundaries, time-grid distance, and the configured gap policy rather than checking only source row counts. Do not invent history, shorten `P` or `H`, or substitute another model to make an excluded series eligible.

Capture requested groups/origins before PF filtering and compare them with the eligible dataset index. Do not rely only on upstream warnings, which can be overlooked. If dataset construction removes every window, surface that specific failure as the wrapper's clear no-eligible-windows error; do not relabel unrelated construction failures. For successful operations, expose coverage through a documented result/report interface and logs. Prediction reports must make omitted requested groups/origins visible. For included prediction windows, verify complete `H × K` output coverage and unique forecast keys; unexpected missing model outputs are execution errors, not eligibility exclusions.

The wrapper follows [Implementation Plan §7.1](IMPLEMENTATION_PLAN.md#71-inference-input--output-contract) for evaluation. Use the custom model’s point forecasts directly. For probabilistic comparisons, prediction and evaluation share PF’s native 0.5 quantile, including for DeepAR. Report MAE, pooled RMSE and dimensionless SMAPE separately for each KPI and horizon, plus a per-KPI summary. Weight groups and horizons equally, independently of training loss weights. Average squared errors before taking the square root for RMSE.

Evaluation scores eligible forecasts only and reports the evaluated population, counts, and exclusions alongside metrics. Partial coverage is allowed, but must not be presented as full-population performance. Training, validation and test evaluation include PF-forward-filled labels at internal timestamp gaps. The wrapper reports them separately and computes one set of evaluation metrics including those labels (Implementation Plan §§4.3 and 4.8). Missing actuals in existing rows remain invalid. Training and validation likewise report eligible window counts and exclusions separately.

Add regression cases for mixed eligible/short groups, entirely ineligible inputs in each operation, exactly `P` history steps with `lags=None`, split-boundary exclusions, and complete outputs for included windows. Verify continuation with a report for partial coverage and failure only for zero coverage within this eligibility policy.

## 7. Implementation and validation

Build the schema and input adapter first, then static/dynamic feature tokenizers, same-step feature self-attention and summary-token extraction, direct temporal sequence assembly, and the shared causal backbone and forecast head.

An initial configuration to evaluate is `hidden_size=32` (`d_f=D=32`), two feature-attention layers with four heads, two temporal layers with four heads, and dropout `0.1`. Both stages use feedforward width `4 * hidden_size` (128 by default). These are starting settings, not tuned recommendations; each attention width must be divisible by its head count.

The temporal sequence still has only `P + H` tokens. Feature-attention pair counts scale with `P * (F_s + F_p + 1)^2 + H * (F_s + F_f + 1)^2`, while temporal-attention pair counts scale with `(P + H)^2`, per sample/head/layer of the respective stage. This adds within-step computation without making every time–feature pair part of one global attention sequence. Measure actual memory and runtime as well as forecast quality.

Run the following checks in evaluation mode with frozen preprocessing:

1. **Schema and tokenizer identity:** verify field IDs, numerical transformations, categorical vocabularies, and shared tokenizer parameters for fields present in both periods. Future tokens must contain no permanently unknown fields.
2. **Feature-stage isolation:** changing a dynamic feature at one timestamp must not change another timestamp's pooled representation before temporal attention.
3. **Future-unknown invariance:** changing actual future unknown values in the source batch must leave predictions unchanged, including through preprocessing and derived features.
4. **Promo causality:** changing inputs after horizon `h` must leave predictions through `h` unchanged up to numerical tolerance. Explicitly test changes to `promo_3` against horizon 1 and 2 outputs.
5. **Label separation:** changing future labels alone must not change predictions; it may change the loss.
6. **Input validation and causality.** Verify finite prepared inputs, placeholder invariance, rejection of variable lengths and a causal mask in every temporal layer.
7. **Shapes, alignment, and scales:** check intermediate feature tensors, the final `[B, H, K]` output, timestamp alignment, and target units. Verify per-target transformations for multiple targets.
8. **Model benchmark:** the separate benchmark/promotion process compares PF’s directly instantiated `Baseline()`, TFT, and the tokenizer-based custom model. Baseline repeats each group’s last historical value per KPI across the horizon at each origin. Seasonal naïve forecasting is a future benchmark enhancement outside the current promotion criteria. Report accuracy, runtime, memory, and parameter count using the preregistered evaluation protocol. No concat feature-encoder variant or tokenizer-versus-concat ablation is required; this benchmark evaluates the complete architecture and does not isolate the tokenizer's contribution.

Later horizons are allowed, but not guaranteed, to respond to changed promo values. Invariance to prohibited information is the required property. Do not attribute whole-model benchmark gains specifically to feature tokenization; its isolated contribution is not measured by this comparison.

## 8. Ordered coding specification

Implement these steps in order. Each step must pass its checks before the next is integrated. This is a specification, not a report of executed model tests.

### Step 1 — Fix the first implementation contract

Use fixed history length `P >= 1`, horizon `H >= 1`, and `K >= 1` continuous targets. Use homogeneous feature schemas within a batch. Start with point forecasts, float32 numerical values and int64 categorical IDs. Reject variable sequence lengths, grouped categorical variables, and categorical targets with explicit errors until separately implemented and tested. Empty feature groups are supported.

Use the feature tokenizer and within-step feature transformer as the sole feature encoder. Do not introduce a `feature_encoder` switch or a concat alternative. Dataset normalization remains upstream of tokenization.

Use direct multi-horizon prediction. Do not add shifted future targets, teacher forcing, prediction feedback, or a loop over forecast horizons. Later horizons receive earlier hidden representations through causal attention. Autoregression is an experimental alternative, not an assumed accuracy improvement.

For the custom model topology and initial capability restrictions, this document supersedes the older encoder/cross-attention design and conflicting custom-model capabilities in `IMPLEMENTATION_PLAN.md`. Retain that plan's pipeline-first delivery, checkpoint requirements, and benchmark gate before default-model promotion. Reuse its framework loss facilities for point-compatible losses. Synchronize the custom model's registry, dataset configuration, validation, and documentation with the decisions below; TFT's capabilities remain unchanged.

| Area | Initial implementation | Deferred scope |
|---|---|---|
| Losses and target weights | Upstream MAE, RMSE, SMAPE, and compatible `MultiLoss`; default weights of 1 or caller-supplied weights | QuantileLoss with quantile outputs |
| Target normalization | Frozen `GroupNormalizer` per full series key and target, default `transformation=None`, with supported per-target transformations; `MultiNormalizer` for multiple targets | `EncoderNormalizer` is a candidate for future review, with no commitment to v2 |
| Predictions | Point forecasts | Quantile forecasts as a future/v2 enhancement |
| Sequence lengths | Fixed configured history `P` and horizon `H` | Variable lengths and temporal padding as future/v2 enhancements |

Configure `min_encoder_length=max_encoder_length=P`, `min_prediction_length=max_prediction_length=H`, and disable length randomization. Validate actual batch lengths as well as configuration. Reject unsupported losses, normalizers, or sequence lengths before training. Fixed lengths are selected per model configuration, not prescribed globally for every dataset.

### Step 2 — Create explicit module boundaries

| Proposed module | Responsibility |
|---|---|
| `models/feature_schema.py` | Serializable feature definitions, ordered field lists, and validation |
| `data/feature_adapter.py` | Select and sanitize dataset fields; produce model-only inputs |
| `models/nn/feature_tokenizer.py` | Per-field tokenizers for static and dynamic fields; static tokens computed once and broadcast |
| `models/nn/feature_mixer.py` | Full same-step feature self-attention and updated summary-token extraction |
| `models/feature_causal_core.py` | Direct concatenation of feature summaries, position and phase embeddings, causal temporal layers and point forecast head |
| `models/transformer.py` | PyTorch Forecasting wrapper, scale conversion, framework output |

Keep the core an ordinary `torch.nn.Module`; it must not receive the full dataset batch or target labels. Create parameters in constructors, never inside `forward`. Store learned submodules in `ModuleList` or `ModuleDict`, not ordinary Python containers. Use stable generated module keys rather than arbitrary column names containing dots.

### Step 3 — Freeze the schema and tensor interfaces

Persist ordered lists for historical numerical/categorical fields, future numerical/categorical fields, static fields, and targets. Future lists must be subsets of permitted known fields. Target fields must appear exactly once in history and never in future. Store each field's scaler/vocabulary metadata and stable identity.

Represent each dynamic path using numerical values `[B,T,N]` and categorical IDs `[B,T,C]`. History uses `T=P`; future uses `T=H`. Static tensors omit `T` and are tokenized to `[B,F_s,d_f]`. Keep static and dynamic schema lists disjoint. Empty groups use width-zero tensors, never `None`. Token order is numerical fields followed by categorical fields in schema order.

Validate rank, batch size, time length, feature width, dtype, and device at the adapter boundary. Reject nonfinite observed numerical values and invalid observed category IDs. Error messages must identify the field and failing contract. Do not silently reorder fields using alphabetical sorting.

### Step 4 — Implement and test the adapter before the model

Build column-index maps from dataset metadata once. Select historical and future columns independently. Extract static values from a valid historical step and validate that declared static fields are constant within a series. Do not use decoder static values as an alternative source.

Validate the prepared tensors from §3.5. Do not infer missingness from values, create availability tensors or impute inside the adapter.

Use frozen training preprocessing. Validation reuses fitted dataset parameters and includes historical context without admitting validation labels into scaler fitting. For inference, any required dummy future target columns remain outside model inputs. Test the adapter with deliberately shuffled dataframe columns and distinctive sentinel values for each field.

### Step 5 — Implement the tokenizer

For each numerical field, apply its `nn.Linear(1, hidden_size)` to `value.unsqueeze(-1)`. The bias is the numerical identity vector.

Build one shared `MultiEmbedding` for all categorical fields using a dictionary of stable field keys mapped to `(fitted_vocabulary_size, hidden_size)` and the corresponding ordered `x_categoricals`. Include the reserved unknown ID in each vocabulary. Use `embedding_paddings=[]` so its embedding remains trainable. Skip this module for an entirely numerical schema.

For each selected field, compute `embeddings[key](ids) + identity[key]`. Index the shared tables in each path’s schema order so history and future can have different field sets. Never look up historical-only fields for future steps. Test unequal vocabulary sizes, shared weights, unknown IDs and empty categorical paths at both default and non-default widths.

Stack tokens on the feature axis to obtain `[B,T,N+C,d_f]`. If there are no fields, construct `[B,T,0,d_f]` on the input device. Check numerical token values against hand-set parameters; verify finite backward gradients.

### Step 6 — Combine static/dynamic tokens and extract the summary

Apply Step 5's tokenizer rules to static numerical and categorical fields to obtain `[B,F_s,d_f]`. Reuse the same implementation with field-specific parameters; the same static parameters serve both temporal paths. For an implementation requiring a time axis, temporarily use `T=1` and remove only that axis with `squeeze(1)`. No separate static encoder MLP, `d_s` setting, static projection, or default context parameter is required.

For each path, accept dynamic tokens `[B,T,F,d_f]` and static tokens `[B,F_s,d_f]`. Expand static tokens with `static_tokens[:,None,:,:].expand(-1,T,-1,-1)`. Expand a single learned summary parameter of shape `[1,1,1,d_f]` to `[B,T,1,d_f]`. Concatenate `[summary, static, dynamic]` along dimension 2, then use `reshape(B*T,1+F_s+F,d_f)`. Do not mutate expanded views in place or use `view` where contiguity is not guaranteed.

Use two independently constructed `TransformerEncoderLayer` modules with `d_model=hidden_size`, four heads, feedforward width `4 * hidden_size` (128 by default), GELU, dropout 0.1, `batch_first=True`, and `norm_first=True`. Share this stack between history and future. Apply full feature self-attention without a causal mask. Retain the transformer's standard feedforward sublayers. Apply final LayerNorm, select `output[:,0,:]`, and reshape to `[B,T,hidden_size]`. This selection is the entire summary-pooling operation; do not add a mean-pooling or feature-flattening layer.

Verify no-static, static-only and summary-only (`F_s=F=0`) cases. Verify identical initial static tokens across timestamps, finite gradients to exercised static tokenizers, and isolation between timestamps when perturbing a dynamic input. Changing a static input may affect all timestamps and is not an isolation failure.

### Step 7 — Implement the temporal core

Concatenate historical and future summary outputs directly along dimension 1; both already have width `hidden_size`. Do not insert a post-feature-transformer linear layer or MLP. Add learned position embeddings for indices `0..P+H-1` and a two-entry phase embedding: history zero, future one.

Construct a boolean `[P+H,P+H]` mask with `True` strictly above the diagonal. Register it as a nonpersistent buffer so device moves work and it can be reconstructed from configuration. Use two independently constructed temporal layers with width `hidden_size`, four heads, feedforward width `4 * hidden_size` (128 by default), GELU, dropout 0.1, `batch_first=True`, and `norm_first=True`. Pass the causal mask to every layer. Do not use functional attention without rechecking its mask convention.

Apply final LayerNorm, select `states[:, P:P+H, :]`, and apply `Linear(hidden_size,K)`. Return normalized point predictions `[B,H,K]`; preserve dimensions when `B`, `H`, or `K` equals one. No temporal padding mask is needed under the fixed-length contract; unequal lengths must raise an error.

### Step 8 — Integrate scales and the training framework

Use an explicitly configured frozen `GroupNormalizer` for each continuous target, with `transformation=None` by default and supported upstream transformations configurable per target; use `MultiNormalizer` for multiple targets. Reuse upstream normalization and inverse transformation. Do not allow automatic selection to silently choose `EncoderNormalizer`; validate supplied normalizers before training. Encoder-window normalization is a candidate for future review, not a required v2 feature. Such a review must distinguish frozen training-partition preprocessing from input-dependent window normalization: whole-window historical statistics preserve the forecast-origin boundary but introduce forward-time dependence of earlier historical tokens on later historical observations in that window.

**Per-series scaling.** For each continuous target of `TMTransformer`, use `GroupNormalizer(groups=list(group_ids), scale_by_group=False, transformation=None)` by default. Require the complete ordered series key and joint grouping for every target, including when overriding the transformation. For example, with `group_ids=["store", "product"]`, fit one center and scale per store–product pair for each KPI. Keep this grouping even when group embeddings and `add_target_scales` are disabled.

**Group ID × KPI normalization.** With sales as the only KPI and ten groups retained for fitting, one `GroupNormalizer` fits ten center–scale pairs on the training partition. For multiple KPIs, use one `GroupNormalizer` per KPI inside `MultiNormalizer` in target order. Ten groups and three KPIs yield thirty fitted pairs. Use the matching pair to normalize each historical target input and restore predictions to original units. Loss labels stay in original units. Other numerical covariates use their own dataset scalers.

**Target domains and transformations.** `transformation=None` permits negative forecasts and remains appropriate for signed targets. For targets requiring constrained outputs, permit supported upstream choices such as `relu` or `softplus` through each target's GroupNormalizer; reuse PF's transformation and output-rescaling path rather than adding a custom output clamp or inverse. Freeze the chosen transformation and fitted statistics together. Validate observed values and inference placeholders against the configured domain and test zero/boundary inputs, finite gradients, and original-unit output behavior before advertising a transformation as supported. PF 1.8's `log1p` output reversal uses `exp`, not `expm1`; document and test the upstream semantics rather than assuming an exact log1p round trip. See the [versioned encoder source](https://pytorch-forecasting.readthedocs.io/en/v1.8.0/_modules/pytorch_forecasting/data/encoders.html). Save each target's transformation in target order with its fitted normalizer.

**Drift and stale scales.** Frozen center/scale values do not adapt when a series changes level. Enabling `add_target_scales` only exposes those same statistics; it does not refresh them. Values outside the training normalization range are not automatically invalid, but performance under distribution shift is uncertain. Evaluate chronological periods containing level changes, and refresh model weights and preprocessing together through retraining when needed. Do not refit scalers alone beneath an existing checkpoint, clip valid shifted inputs to the training range, or use held-out or unavailable inference labels to refresh statistics. EncoderNormalizer remains future review only, with no v2 commitment.

**Group identity and embeddings.** The shared pipeline owns the separate encodings in Implementation Plan §§4.3 and 4.7. PF uses matching identity codes for grouping and normalization. The adapter receives a separate static categorical copy only when a group embedding is requested (off by default). Tokenize that copy once and keep the series identifiers out of the learned schema. Restore the saved field mapping on reload.

**Single-observation series.** Before fitting preprocessing, the shared pipeline excludes and reports full series keys with fewer than two actual training observations. A single observation can yield an undefined standard deviation. Preserve the original history for later windows. Once eligible, these series use the same frozen fallback as unseen keys. The two-observation threshold for fitting statistics is separate from the fixed `P + H` window requirement. An explicit refit reassesses counts on its own training partition.

**Unseen series.** Permit new groups with sufficient observed history and required covariates, reusing GroupNormalizer's fitted fallback statistics instead of estimating a new scaler at inference. Upstream fallback uses medians of fitted group parameters; it is not a newly fitted scale for the unseen series. Extend only temporary copies of the identity mappings for new key values. Keep the saved mappings and embedding tables frozen. Distinct series may share an unknown embedding. A new combination of known components keeps their learned embeddings and uses the joint scale fallback. An unseen observed category uses its reserved unknown-category representation. This supports new groups with history, not forecasting without observations. Report groups with insufficient history as excluded under the window-coverage policy in §6.2; reject invalid domains or incompatible encoders with clear errors. Verify the complete dataset-to-output path rather than treating normalizer fallback alone as proof of support.

For one target require a scalar dataset target name and a configured upstream point-compatible loss, such as `MAE()`, `RMSE()`, or `SMAPE()`. For multiple targets require an ordered list and separately instantiated component losses in `MultiLoss`. Use the package's default component weights of 1 unless the caller supplies `MultiLoss(..., weights=[...])` in target order. No custom weighting algorithm or automatic scale-balancing policy is required; equal original-unit MAE weights do not imply equal influence across differently scaled targets. Validate component losses, weight count, and output compatibility. Defer `QuantileLoss` until the quantile prediction head is implemented.

Split normalized core output into `[B,H,1]` tensors in target order for the multi-target wrapper. Call `transform_output(prediction=..., target_scale=x["target_scale"])` exactly once, then `to_network_output(prediction=...)`. Keep labels unscaled and pass them through the framework training path. Do not implement a second training loop or inverse transformation.

When inheriting `BaseModelWithCovariates`, explicitly consume and serialize the covariate metadata arguments injected by `from_dataset`; do not blindly forward them to `BaseModel.__init__`. Check constructor signatures against the installed, locked version. The [PF 1.8 base-model source](https://pytorch-forecasting.readthedocs.io/en/v1.8.0/_modules/pytorch_forecasting/models/base/_base_model.html) defines this integration boundary.

Test one target and two targets with different units, including nonzero normalization centers. Compare original-scale predictions against the configured upstream transformation semantics, including hand-calculated affine inversion for the default. Test mixed per-target transformations, zero/boundary cases, finite forward/backward values, placeholder invariance, and constrained output ranges where configured. Test unseen groups end to end with optional group-ID features and generated scale tokens enabled/disabled. Add chronological level-shift evaluation and ensure inference leaves fitted preprocessing unchanged. Confirm that no future-label tensor reaches the core.

Verify that PF’s internal group IDs retrieve the correct fitted statistics for each series. Use two known series with distinct centers and scales and two unseen series with sufficient history. Check `x["target_scale"]` and original-unit predictions against the expected per-KPI statistics or fitted median fallback, and preserve distinct output keys even when unseen series share an unknown embedding. Repeat with group embeddings and scale tokens enabled and disabled, including after reload.

### Step 9 — Add mandatory regression checks

Use small CPU fixtures, fixed seeds, float32, and `eval()` for invariance tests. Start with `P=4`, `H=3`, `B=2`, and two targets. Use `torch.testing.assert_close` with `rtol=1e-5, atol=1e-6` for unchanged outputs. Test singleton dimensions separately. Verify direct concatenation of feature-summary outputs before position/phase additions, with no intervening learned projection. Verify default width 32 and a non-default compatible width (for example 64) through both stages and output generation; reject widths not divisible by either stage's head count.

| Check | Required result |
|---|---|
| Change excluded future observations and labels | Predictions unchanged; changed labels may change loss |
| Change future step 3 promo | Forecast steps 1 and 2 unchanged |
| Change a dynamic input at one step before summary extraction | Other steps' summary outputs unchanged |
| Inspect adapter outputs and tokenizer parameters | No availability tensors, numerical missing vectors or separate unavailable IDs |
| Backpropagate an early-horizon output | Zero gradient to later future numerical inputs |
| Backpropagate a nontrivial training loss | Finite gradients and an optimizer update to exercised parameters |
| No static fields, static-only steps, and summary-only steps | Correct finite output shapes in all cases |
| Broadcast static tokens and backpropagate loss | Identical initial tokens at each step; finite gradients to exercised static parameters |

Do not require every later prediction to change after a permitted input perturbation. Add separate small, controlled learning fixtures to demonstrate each required input path:

| Fixture | Target depends on | Required evidence |
|---|---|---|
| History | A historical target value at a specified position | Historical inputs reach the prediction |
| Future-known | The current forecast step's promotion value | Future-known inputs reach the prediction |
| Static numerical | A static numerical feature | Static numerical tokens reach the prediction |
| Static categorical | A static categorical feature | Static categorical tokens reach the prediction |

Vary each tested input independently of other features and eliminate shortcuts through group identity, target scaling, or correlated inputs. Keep preprocessing fixed for these fixtures. Predefine each fixture, seed, training budget, evaluation examples, baseline, and acceptance threshold before using it as a regression gate. A combined promo-plus-history fixture merely beating a constant is insufficient: it can pass while one path is disconnected. Retain the prohibited-information invariance tests alongside these positive wiring checks. These are component-connectivity checks, not claims of forecasting quality.

Also verify rejection of non-None `lags`, supported point losses and supplied target weights, and early rejection of unsupported configurations.

### Step 10 — Persist and hand off

Save the architecture identifier, exact configuration, ordered schema, category mappings, target order, configured losses and target weights, dataset preprocessing parameters, and dependency versions. Reconstruct all modules before loading weights. Reject incompatible schema or configuration rather than loading partially with `strict=False`. Follow [Implementation Plan §7.2](IMPLEMENTATION_PLAN.md#72-checkpoint-state--metadata-x-e1). Use Lightning to save `model.ckpt` with PF's fitted dataset parameters and keep wrapper settings in `metadata.json`. Restore trusted bundles through `TMTransformer.load_from_checkpoint()`. The shared wrapper recreates Baseline from fitted dataset parameters without training and requires prior registration for user-defined models.

During the implementation plan’s Step 7, register `TMTransformer` as `"encoder_decoder"` before running Gate 7. TFT remains the default.

After implementing persistence, test both widths from Step 9 in a fresh process, including unseen-group fallback. Require exact weights, configuration, schema, mappings, preprocessing and forecast keys. Compare evaluation predictions with `torch.testing.assert_close` using `rtol=1e-5, atol=1e-6`.

The README must explain `lags=None` and the seven-step history example in §6.2. Also document caller responsibility for origin-available known covariates, supported losses and optional upstream target weights, frozen target normalization, fixed lengths, and the deferred features listed in Step 1. Document the generated-feature defaults in §6.1, their per-training-run overrides, metadata-driven inclusion, and persistence for inference. Document `transformation=None` as the default, supported per-target transformations and domain constraints, frozen-scale drift and joint retraining, and upstream unseen-group fallback with required history. Document partial-coverage reporting for all four operations and the no-eligible-windows error policy in §6.2. Label `EncoderNormalizer` as future review only, without a v2 commitment.

For the v1 promotion benchmark, use the same calendar boundaries and held-out dates for all models. Compare their returned forecast keys before scoring and skip promotion if coverage differs. Selecting a common eligible population in advance is a future improvement (Implementation Plan §2).

**Release verification.** The [implementation plan](IMPLEMENTATION_PLAN.md) owns the shared checks. Gate 1 verifies a clean dependency installation, imports, native PF checkpoint restoration, Optuna pruning and MLflow metric readback before locking versions. Gate 5 exercises DeepAR and a registered test model through training, prediction, evaluation and fresh-process restoration.

Gate 7 tests the custom model through the same tuner. Complete at least two small trials with compatible widths, reject incompatible width/head combinations and verify that a fresh refit uses the winning configuration and best epoch count. Keep test data out of refitting and check finite predictions and complete forecast keys.

The implementation completion report must list implemented files, executed checks and results, unsupported inputs, and any deviations. Passing unit checks does not establish forecasting quality. Run the existing benchmark/promotion process separately; keep alternative architectures out of this implementation.

## 9. Other alternatives — brief reference

Calendar-aligned lags are a future pipeline improvement for lag-capable models only. The custom model retains `lags=None`.

**Future consideration: model-aware missingness, with no release commitment.** Review per-field availability masks, learned numerical missing vectors and separate unavailable categorical IDs together. Avoid treating a filled numerical value as a real measurement when the original value is missing. Preserve an availability mask before preprocessing and use the tokenizer's learned missing vector instead of a value-derived token, allowing attention to combine the remaining available information. Reuse PF capabilities where possible and review its dataset integration before implementation: PF may still require finite storage placeholders, so this proposal does not promise that raw NaNs can pass through TimeSeriesDataSet, scaling, or attention. Such placeholders are storage/sanitization values only and must not become observed-value tokens or influence fitted statistics. Missing-timestep generation and missing cells in existing rows must be handled separately, with masks aligned through both paths. This avoids numerical imputation as model input; it does not require the transformer to reconstruct the missing measurement or guarantee accuracy.

Fit preprocessing on observed training values, and train or retrain the model with representative missingness so the missing vectors learn useful representations; do not enable previously untrained missing-token paths only at inference. Test mask transport, gap-row alignment, finite gradients, invariance to placeholder payloads, and leakage boundaries. This feature leaves the separate forecast-label policy in §6.2 unchanged. Future unknown covariates still have no tokens. The v1 tokenizer without availability masks remains unchanged until this complete path is implemented and tested.

| Alternative | Idea and reason to consider it |
|---|---|
| Optional post-summary history/future projections | Future consideration, with no release commitment: compare direct summary inputs with separate learned `Linear(hidden_size, hidden_size)` transformations for history and future. These could adapt the shared feature summaries to different historical/future input distributions even when `D = d_f`. They are not needed for dimensional alignment; phase embeddings and the temporal backbone already provide differentiation and further transformation. Additional parameters have no demonstrated accuracy benefit here. Keep them absent initially and evaluate under matched splits and training/tuning budgets before adoption. |
| Uniform feature layout with placeholders | Keep identical fields across history/future; replace unavailable numerical values with neutral values plus flags and categorical values with unavailable IDs before learned processing. Useful when a uniform schema is required. |
| Variable-trajectory tokens | Encode each variable's history as one token, as in [iTransformer](https://arxiv.org/abs/2310.06625). Useful for variable relationships, but causality across forecast horizons needs explicit design; masking variable order does not impose temporal causality. |
| Global time–feature tokens | Retain every feature at every step in one attention sequence. Offers finer interactions at higher cost and requires a mask based on timestamps, not arbitrary feature order. |
| Separate static, categorical, and numerical branches | Encode branches separately and fuse representations per step. Adds specialization and complexity; every temporal branch and temporal fusion layer must remain causal. Static-field attention needs no temporal causal mask. |
| Separate static encoder | Compress static fields with an MLP or a separate static transformer before fusion. An alternative if many static fields make repeating them expensive; the main design uses joint static/dynamic feature attention. |
| Autoregressive target feedback | Feed previous predicted targets into later steps. Requires separate training/inference handling and sequential generation; the main design uses direct multi-horizon prediction. |
| Full future-schedule attention | Let every forecast position use all known future inputs. This changes the forecasting contract and **does not satisfy the current promo-through-horizon requirement**. |
