# QML Space: final results aur Hinglish summary

## Summary: verdict RED hai

Humara best quantum model (V1) XGBoost se haar gaya: F2 0.409 vs 0.466. Latest-risk rule aur apne classical twin ke saath woh barabar raha. Isliye rule hi main alert rahe, aur quantum model experimental.

### Kya try kiya

- **V0:** purana 8-qubit circuit.
- **V1:** circuit sirf rule ki galti theek karta hai.
- **V2:** warnings ko time order mein padhta hai.
- **V3:** 8 ki jagah 24 features use karta hai.
- **V4:** batata hai ki model kitna sure hai.
- Har version ka ek classical twin bhi banaya: lagbhag same size, same tuning budget, same 10 seeds.
- 4 aur designs 3 seeds par check kiye: quantum kernel, chhote circuits ka mixture, XGBoost mein quantum features, aur tensor network (yeh classical method hai).

### Kya chala

- Sirf V1 pass hua. V0 se F2 0.026 badha, lekin bahut kam margin se (95% interval 0.0003 se 0.052).
- Rule ke comparison mein V1 ne average 35 false alarms kam diye, par 3 risky events zyada miss kiye.

### Kya nahi chala

- V2, V3 aur V4 ne F2 nahi badhaya. V3 ne false alarms kam kiye, par risky events bhi zyada miss kiye.
- V4 ka uncertainty score galtiyan pakadne mein threshold se simple distance se bhi kamzor nikla.
- XGBoost mein quantum features jodne se fayda nahi dikha: 0.468 vs 0.473 (3 seeds).

### Reasons jo humne test kiye

- **Quantum part ka alag fayda nahi dikha.** Paanchon versions apne classical twin se tie hain.
- **Entanglement ka fayda saabit nahi hua.** CNOT gates hatane par F2 0.013 gira, par yeh noise ke andar hai.
- **Rule se aage bahut kam mila.** Sirf threshold tune kiya hua rule 0.416 deta hai, V1 0.409.

### Reasons jo abhi guess hain

- Sirf 66 risky events hain, isliye chhota fayda noise mein chhup sakta hai.
- Risk aksar baad ki tracking se badalta hai, aur woh information 2 din pehle ki warnings mein shayad hai hi nahi.
- Tables wale data par trees aksar strong hote hain. XGBoost ko saare features bhi mile, circuit ko 8 se 24.

## Final results table aur charts

Cross-validation, 8,293 training events (66 risky), 10 seeds ka average ± standard deviation. Yeh numbers ab freeze hain.

| Model | F2 | Recall | Precision | PR-AUC | Pakde (66 mein se) | False alarms | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Always safe | 0 | 0 | none | 0.008 | 0 | 0 | 99.20% |
| **XGBoost, all features** | **0.466 ± 0.010** | 0.680 | 0.206 | 0.378 | 44.9 | 173 | 97.66% |
| XGBoost, 8 features | 0.435 ± 0.020 | 0.644 | 0.189 | 0.291 | 42.5 | 182 | 97.52% |
| Latest-risk rule | 0.411 | 0.712 | 0.153 | 0.220 | 47.0 | 261 | 96.62% |
| **V1 + residual (kept)** | **0.409 ± 0.016** | 0.662 | 0.162 | 0.255 | 43.7 | 226 | 97.01% |
| V3 + re-uploading | 0.407 ± 0.024 | 0.591 | 0.183 | 0.272 | 39.0 | 175 | 97.56% |
| V4 + uncertainty | 0.406 ± 0.017 | 0.662 | 0.160 | 0.256 | 43.7 | 230 | 96.96% |
| V2 + temporal | 0.404 ± 0.025 | 0.648 | 0.162 | 0.253 | 42.8 | 222 | 97.05% |
| V1 classical twin | 0.401 ± 0.017 | 0.655 | 0.157 | 0.258 | 43.2 | 231 | 96.94% |
| All modules together | 0.398 ± 0.019 | 0.541 | 0.196 | 0.288 | 35.7 | 149 | 97.84% |
| V0 original circuit | 0.383 ± 0.019 | 0.579 | 0.166 | 0.290 | 38.2 | 196 | 97.31% |

Always safe ki accuracy sabse zyada hai, phir bhi woh ek bhi risky event nahi pakadta. Isliye accuracy yahan sahi score nahi hai.

### Published results ke saath comparison

Yeh official ESA test set hai (2,167 events, 150 risky), jahan data, split aur metric match karte hain. **Humare scores yahan clean nahi hain**, kyunki yeh test set pehle khul chuka hai.

| Model | ESA score (kam behtar) | F2 | Recall | Precision | False alarms |
| --- | --- | --- | --- | --- | --- |
| [Challenge winner, sesc](https://arxiv.org/pdf/2008.03069v2.pdf) | 0.556 | 0.733 | not published | not published | not published |
| [Second place, dietmarw](https://arxiv.org/pdf/2008.03069v2.pdf) | 0.571 | 0.765 | not published | not published | not published |
| Latest-risk rule | 0.694 | 0.739 | 0.767 | 0.646 | 63 |
| V1 classical twin | 0.754 ± 0.060 | 0.704 ± 0.037 | 0.717 | 0.660 | 56 |
| V1 quantum | 0.768 ± 0.100 | 0.698 ± 0.052 | 0.713 | 0.653 | 58 |
| XGBoost, all features | 1.162 ± 0.079 | 0.643 ± 0.016 | 0.633 | 0.690 | 43 |

Is test set par bhi quantum model rule se peeche hai. XGBoost yahan sabse neeche hai, isliye uski cross-validation jeet ko bhi pakki na maanein. Dhyan dein ki test set mein 7% events risky hain, training mein sirf 0.8%.

### Teen charts

![F2 scores with 95% intervals: XGBoost 0.466, latest-risk rule 0.411, V1 0.409](../../research/results/chart1_f2.png)

![V0 to V4 next to their classical twins: every difference interval includes zero](../../research/results/chart2_twins.png)

![Risky events caught against false alarms for each model](../../research/results/chart3_caught_vs_false_alarms.png)

## Clean test ke liye naya real data

**Seedha jawab: aisa koi naya public dataset nahi mila jis par humara model clean test ho sake.**

| Source | Kya hai | Kaam aayega? |
| --- | --- | --- |
| [ESA challenge data](https://zenodo.org/records/4463683) | Real warnings, jo hum use kar rahe hain | Nahi, test set aur 599 extra events dono khul chuke hain |
| [Space-Track public warnings](https://orbveil.com/blog/validating-satellite-conjunction-screening-against-real-data/) | Real warnings, free account se | Adhoora: risk, miss distance aur time milte hain. Humare model ko Mahalanobis distance aur max risk scaling bhi chahiye, jo mujhe public fields mein nahi mile |
| [Space-Track full warnings](https://www.space-track.org/documentation) | Poori details ke saath | Haan, par yeh satellite owners aur operators ke liye hain |
| [SpaceMapper](https://spacemapper.cn/en-us/conjunctions/) | Public orbits se calculate kiye hue estimates | Nahi, yeh operators ki real warnings nahi hain |

**Aapse kya chahiye (koi ek raasta)**

1. **Best option:** ESA Space Debris Office ya kisi satellite operator se 2019 ke baad ki anonymized warnings maangein. Har event ki poori warning history aur final risk chahiye. Ek professor ya institute ki email se request karna behtar rahega.
2. **Chhota option:** Space-Track par free account banayein aur likhit permission lein ki data research mein use ho sakta hai. Unki terms bina approval ke data aage dene se rokti hain. Isse sirf rule aur ek chhota model test ho payega, humara V1 nahi.

Password mujhe na bhejein. Data aane par models pehle se freeze hain, toh test sirf ek baar chalega. Risky events kam hote hain, isliye hazaaron events chahiye honge.

## Examiner ke 10 sawaal

1. **Kya aapka quantum model classical se behtar hai?** Nahi. XGBoost ka F2 0.466 hai aur humara 0.409. Farak ka 95% interval poora zero se neeche hai (-0.106 se -0.007).
2. **Toh is project ka fayda kya hai?** Ek fair comparison: same folds, same seeds, classical twin, aur rules pehle se likhe hue. Isse pata chala ki is data par yeh quantum approach fayda nahi deti.
3. **Accuracy 97% hai, kya yeh achhi nahi?** Nahi. Sab ko safe bolne par 99.2% milta hai, lekin ek bhi risky event nahi pakda jata. Isliye recall aur F2 dekhte hain.
4. **F2 hi kyun?** Risky event miss karna false alarm se zyada mehenga hai. F2 recall ko zyada weight deta hai, aur ESA challenge ka score bhi F2 use karta hai.
5. **Classical twin kya hai?** Same design, bas circuit ki jagah lagbhag same size ka chhota neural network. V1 mein 74 trainable values hain, twin mein 73. Farak +0.008 hai aur interval mein zero aata hai, yaani tie.
6. **Data leakage kaise roka?** Split event ke hisaab se hai. Scaling, feature selection aur threshold sirf training folds se bane. Sirf 2 din ya usse pehle ki warnings use ki.
7. **Kya test set clean hai?** Nahi. ESA test set aur 599 extra events dono khul chuke hain. V1 pehle bhi inhi seeds par dekha gaya tha. Isliye final claim sirf cross-validation ka hai.
8. **Kya barren plateau problem hai?** 8 qubits par training ho jaati hai. Lekin har 2 qubits badhane par gradient variance lagbhag 4 se 5 guna girta hai, toh bada circuit train karna mushkil hoga. 2 se 10 qubits aur 1 se 8 layers mein F2 0.398 se 0.419 ke beech hi raha.
9. **Real quantum computer par chalega?** Humne sirf simulation kiya hai. 1% gate error par purane threshold ke saath F2 0.407 se 0.348 gira. Threshold dobara set karne par nuksan nahi dikha (3 seeds), shayad kyunki score ka bada hissa rule se aata hai.
10. **Kya design naya hai, aur aage kya karenge?** Residual, recurrent aur re-uploading circuits pehle se published hain. Warnings ke beech ke time gap ko qubit rotation banane jaisa kuch humein nahi mila, par search chhoti thi aur us module ne fayda bhi nahi diya. Agla kaam zyada risky events wala naya real data lena hai, naya circuit banana nahi.
