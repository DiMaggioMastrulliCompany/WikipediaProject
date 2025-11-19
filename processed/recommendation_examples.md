## Examples of Recommendations with Explanations

This section shows a few end-to-end recommendation examples. For each scenario, we specify the input titles, list the top-5 recommendations, plot the most influential terms for the top recommendations, and add a short explanation.

### Uni

Input Titles: Texas Tech University System, Google Scholar

| Rank | Title | URL | Score |
| --- | --- | --- | --- |
| 1 | Texas Higher Education Coordinating Board | https://en.wikipedia.org/wiki/Texas_Higher_Education_Coordinating_Board | 0.2679 |
| 2 | Texas Woman's University | https://en.wikipedia.org/wiki/Texas_Woman%27s_University | 0.2656 |
| 3 | Google Maps | https://en.wikipedia.org/wiki/Google_Maps | 0.2617 |
| 4 | Zavala County, Texas | https://en.wikipedia.org/wiki/Zavala_County,_Texas | 0.1683 |
| 5 | Michigan State University | https://en.wikipedia.org/wiki/Michigan_State_University | 0.1586 |

Term Contributions (rank #1) for 'Texas Higher Education Coordinating Board':

![Top terms for rank 1](processed/fig_example_uni_rank1.png)

The model recommended 'Texas Higher Education Coordinating Board' because it shares key terms like
texas, university, texas tech with the user's interest profile derived from Texas Tech University
System; Google Scholar.

Term Contributions (rank #2) for 'Texas Woman's University':

![Top terms for rank 2](processed/fig_example_uni_rank2.png)

The model recommended 'Texas Woman's University' because it shares key terms like texas, university,
college with the user's interest profile derived from Texas Tech University System; Google Scholar.

### History

Input Titles: Ancient Egypt, Bronze Age, Mesopotamia

| Rank | Title | URL | Score |
| --- | --- | --- | --- |
| 1 | Classical antiquity | https://en.wikipedia.org/wiki/Classical_antiquity | 0.2461 |
| 2 | Levant | https://en.wikipedia.org/wiki/Levant | 0.2350 |
| 3 | Iron Age Scandinavia | https://en.wikipedia.org/wiki/Iron_Age_Scandinavia | 0.2182 |
| 4 | American imperialism | https://en.wikipedia.org/wiki/U.S._imperialism | 0.2077 |
| 5 | Science | https://en.wikipedia.org/wiki/Science | 0.1781 |

Term Contributions (rank #1) for 'Classical antiquity':

![Top terms for rank 1](processed/fig_example_history_rank1.png)

The model recommended 'Classical antiquity' because it shares key terms like bc, ancient, age with
the user's interest profile derived from Ancient Egypt; Bronze Age; Mesopotamia.

Term Contributions (rank #2) for 'Levant':

![Top terms for rank 2](processed/fig_example_history_rank2.png)

The model recommended 'Levant' because it shares key terms like archaeology, levant, ancient with
the user's interest profile derived from Ancient Egypt; Bronze Age; Mesopotamia.
