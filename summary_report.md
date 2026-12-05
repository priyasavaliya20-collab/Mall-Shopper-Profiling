
# Mall Shopper Profiling: Summary Report


<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/c8c3be12-2304-4a70-b8e2-db7284b7079a" />





## 1. Business Problem and Dataset

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/f0c7b4e7-e01e-4f7d-b61f-501d5c23b798" />






The mall's marketing team treats all visitors the same, which wastes promotion budget. The goal was to group shoppers into distinct segments so that offers, store mix and events can be targeted. The dataset is `Mall_Customers.csv`: 200 customers, no missing values, with CustomerID, Gender, Age, Annual Income (k$) and Spending Score (1-100).

## 2. Features Used: 2D vs Multi-Dimensional

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/9bbc43a2-8cd1-41b0-a3a7-bec282003203" />





Two experiments were run, both on standardised features:
- **Experiment A (2D):** Annual Income + Spending Score.
- **Experiment B (4 features, labelled "5D" in the notebook):** Age, Income, Spending Score and encoded Gender.

The 2D set scored a silhouette of **0.555**, against **0.314** for the multi-dimensional set. Age and Gender add noise rather than structure, and the scatter of Income vs Spending already shows clear, visually separable groups. 2D was therefore used for the final model, with Age and Gender kept only for profiling.

## 3. Best Algorithm by Internal Metrics

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/f4324da1-c881-43e1-8625-960b53f109ab" />






| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Noise |
|---|---|---|---|---|---|
| K-Means | 5 | 0.555 | 0.572 | 248.6 | 0% |
| Hierarchical (Ward) | 5 | 0.554 | 0.578 | 244.4 | 0% |
| DBSCAN (eps=0.4, min_samples=10) | 4 | **0.597** | **0.473** | **263.6** | 25.5% |

DBSCAN ranked first on all three metrics, but this does not match business intuition. It labels 51 of 200 shoppers (25.5%) as noise, so a quarter of customers would get no persona. K-Means and Hierarchical agree on 98% of customers and give a full, interpretable 5-segment map. K-Means was also perfectly stable across five random seeds. **K-Means was chosen for deployment** and saved with its scaler as `mall_segmentation_model.pkl` and `mall_scaler.pkl`.

## 4. Shopper Segments (K-Means, k = 5)
<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/eeedf229-a7b2-41e4-b98b-b759dc274868" />






- **Big Spenders (39 customers):** Average age ~33, income ~87k$, spending score ~82. Affluent and highly engaged; the prime audience for premium brands and loyalty perks.
- **Young Aspirers (22):** Average age ~25, income ~26k$, spending score ~79. Young shoppers who spend beyond their means; respond to trends, deals and events.
- **Balanced Shoppers (81):** Average age ~43, income ~55k$, spending score ~50. The largest group; moderate on every measure and steady, everyday buyers.
- **Affluent Careful Spenders (35):** Average age ~41, income ~88k$, spending score ~17. High income but low spending; an untapped opportunity that needs better-targeted offers.
- **Budget Shoppers (23):** Average age ~45, income ~26k$, spending score ~21. Low income and low spending; price-sensitive and best served with discounts and value stores.

## 5. Next Steps

<img width="1600" height="500" alt="pic" src="https://github.com/user-attachments/assets/30ea01e5-6f2d-478f-a164-6907302f6b61" />







1. **Gather more behavioural data first.** Income and a spending score are a thin view. Visit frequency, dwell time, category purchases and coupon redemption would give segments that reflect real behaviour, and would give Age and Gender something meaningful to add.
2. **Use semi-supervised methods.** Once the marketing team labels a few hundred shoppers (e.g. through surveys), label propagation or constrained clustering can refine the boundaries, especially for the ambiguous Affluent Careful group.
3. **Build a real-time persona tagging API.** The scaler and model are already saved, so a small FastAPI service could take Income and Spending Score and return a persona for the mall app, enabling personalised push offers.
