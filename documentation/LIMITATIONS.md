# WildfireIQ: Platform Limitations & Boundary Conditions

## 1. Climatological & Geographic Scope
- **Regional Climate Specificity**: The model is trained exclusively on empirical data from mainland Portugal (Mediterranean climate zone, Csa/Csb). While physical principles (VPD, relative humidity) apply globally, regional vegetation fuel loads (maritime pine, eucalyptus, heathland) differ significantly from North American conifer forests or Australian savanna.
- **Microtopography & Wind Tunneling**: ERA5 reanalysis data ($0.25° \times 0.25°$, downscaled in Mesogeos) cannot fully resolve canyon wind acceleration, localized foehn winds, or convective pyrocumulonimbus column dynamics.

---

## 2. Classification vs. Tactical Ignition Forecasting
- **Burned Area Classification**: The dataset contrasts environmental conditions where fires were observed versus unburned controls. The model identifies **environmental propensity for fire survival and spread**, not the occurrence of human arson, accidental ignitions, or lightning strikes.
- **Suppression Effectiveness**: Historical fire perimeters reflect the interaction between environmental fire weather and suppression effort (firefighter response time, aerial water drops). Areas that did not burn under high-risk weather may reflect rapid initial attack rather than low environmental danger.

---

## 3. Probability Calibration in Case-Control Sampling
- In real-world landscapes, the proportion of land that burns on any given day is a tiny fraction of total land area ($< 0.1\%$). Because the historical extraction sampled equal numbers of burned and unburned controls, raw predicted probabilities are calibrated to this 50/50 training distribution, serving as **relative risk scores** rather than absolute regional fire frequency estimates.

---

## 4. Responsible AI & Operational Guidelines
- WildfireIQ outputs must be interpreted as diagnostic risk indicators to support human forestry experts, fire chiefs, and regional planners.
- **Do not use this system as a sole automated trigger for life-safety evacuations or public emergency alerts without human meteorologist corroboration.**
