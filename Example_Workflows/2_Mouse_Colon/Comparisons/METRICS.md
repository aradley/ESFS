# The five metrics of the ES-FMG and cNMF comparison

`ES_FMG_vs_cNMF_Quantification.py` scores how well a set of three features captures the three tissue layers (IEC, LP and serosa) of a colon compartment. It scores the ES-FMG marker genes of the composite expression panels and, in the same way, the cNMF factors matched to them.

## Features

- An ES-FMG gene is represented by its kNN-smoothed expression (`layers["Smoothed_Expression"]`).
- Its matched cNMF factor is the factor whose usage has the smallest correlation distance to that expression. The factor usage is used as cNMF gives it.
- Each feature is clipped at its 99th percentile across all spots and divided by that value.
- A feature claims a spot where its scaled value is at least 0.5.

## Gene sets

Each set lists one gene per layer, in the order IEC (innermost), LP, serosa (outermost).

| Set | IEC | LP | Serosa |
|-----|-----|----|--------|
| `All_Domains` | Igsf9 | Clca3b | Des |
| `Proximal` | Cyp2c55 | Plet1 | Cckar |
| `Mid` | Retnlb | Mptx1 | Frzb |
| `Distal` | Ly6g | Gsdmc3 | Nr4a1 |

## Compartments

The data carry no compartment annotation. A spot is assigned to the proximal, mid or distal compartment from the ES-FMG genes of the `Proximal`, `Mid` and `Distal` sets. The score of a set at a spot is the highest scaled value of its three genes. The spot takes the set with the highest score if that score is at least 0.5, and is left unassigned otherwise.

## Geometry

Spot positions are converted to coordinates with equal units in both directions: (array column, array row x sqrt(3)). Two spots are adjacent when they are within 2.2 units of each other. The direction across the intestinal wall at a spot is the radial direction from the centre of the roll. For a pair of spots it is taken at their midpoint.

## The metrics

All five are computed within one compartment. The winner of a spot is the feature with the highest scaled value. The band is the set of spots of the compartment whose winner has a scaled value of at least 0.5.

| Metric | Definition |
|--------|------------|
| Coverage | The fraction of the compartment's spots claimed by at least one feature |
| Exclusivity | The fraction of the compartment's spots claimed by exactly one feature |
| Stratification | For each of the two layer interfaces (IEC with LP, LP with serosa), every adjacent pair of band spots won by the two layers is given a sign: negative if the inner layer's spot is nearer the centre of the roll along the radial direction, positive otherwise. The ordering of the interface is minus the mean sign, set to 0 if it is negative, and to 0 if there are fewer than 10 pairs. It is multiplied by min(contact / 0.25, 1). Stratification is the mean over the two interfaces |
| Contact | For each interface, the mean of two fractions: the spots of the inner layer adjacent to a spot of the outer layer, and the spots of the outer layer adjacent to a spot of the inner layer. Contact is the mean over the two interfaces |
| Balance | (exp(H) - 1) / 2, where H is the entropy of the shares of band spots won by the three features. It is 1 when the three features win equal shares and 0 when one feature wins every spot |

Each metric is also computed for each layer separately (`Metric_Terms_Per_Layer.png`). Coverage is the fraction of the compartment's spots that the layer's feature claims. Exclusivity is the fraction that it claims and that the feature of an adjacent layer does not. Stratification and contact are averaged over the interfaces the layer takes part in. Balance is the layer's share of the band divided by one third, capped at 1.

## Tests and summary

There are six tests: the `Proximal`, `Mid` and `Distal` sets each in their own compartment, and the `All_Domains` set in each of the three compartments. The five metrics are averaged for each test (`Metric_Composite_Arithmetic.png`) and then across the six tests. The script also reports the geometric mean of the five metrics.

## Null distributions

The null distributions come from 120 draws (seed 0). In each draw, every one of the six tests is run on a new random set of three features: three genes whose kNN-smoothed expression is above zero in 30 to 95% of spots, or three cNMF factors. Each draw gives one mean across the six tests. The z score of an observed mean is its distance from the mean of these 120 values, in units of their standard deviation.

## Parameters

| Parameter | Value |
|-----------|-------|
| Claim threshold | 0.5 |
| Neighbour radius | 2.2 |
| Contact at which stratification counts fully | 0.25 |
| Null draws | 120, seed 0 (50 for `Metric_Per_Layer_Composite.png`) |
