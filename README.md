Information Retrieval, TP2 (Master 2) : pondération des termes (TF, DF, IDF, TF-IDF).

## Exécution
1. Ouvrir `tp2_term_weighting.ipynb` dans Google Colab ou Jupyter.
2. `pip install -r requirements.txt`
3. Exécuter toutes les cellules : les cinq fichiers CSV sont écrits dans `results/`.

## Fonctions implémentées à la main
| Fonction | Rôle |
|---|---|
| `compute_tf` | TF brut d'un document (`Counter` utilisé pour le comptage) |
| `compute_normalized_tf` | TF normalisé : tf(t, d) / nombre de termes du document |
| `compute_df` | DF : un terme compte au plus une fois par document |
| `compute_idf_1` | IDF-1 : log10(N / df) |
| `compute_idf_2` | IDF-2 : log10(1 + N / df) |
| `compute_tfidf_matrix` | TF-IDF : tf(t, d) × idf(t), à partir de nos propres TF et IDF |

Construction des matrices : `build_raw_tf_matrix`, `build_normalized_tf_matrix`. Le vocabulaire fixe `[information, retrieval, system, model]` est conservé dans tous les vecteurs et matrices. pandas sert à l'affichage et à l'export.

## Fonctions de bibliothèque utilisées pour la vérification
- `sklearn.feature_extraction.text.TfidfVectorizer` (`sublinear_tf=False`, `smooth_idf=False`, `norm=None`), utilisé uniquement dans la Partie 4, après notre implémentation.
- `math.log10` et `collections.Counter` pour le cœur du calcul ; `numpy.allclose` pour les vérifications.

## Résultats principaux
| Terme | DF | IDF-1 | IDF-2 |
|---|---|---|---|
| information | 3 | 0,1249 | 0,3680 |
| retrieval | 3 | 0,1249 | 0,3680 |
| system | 3 | 0,1249 | 0,3680 |
| model | 2 | 0,3010 | 0,4771 |

Termes les mieux pondérés (TF brut × IDF-1) : retrieval (D1), system (D2), model (D3 et D4).

## Conclusions
- Un TF élevé ne garantit pas un poids élevé : *system* (TF = 3 en D2) pèse 0,3748, moins que *model* (TF = 2 en D4) qui pèse 0,6021, car son IDF est plus faible.
- Le TF normalisé conserve l'ordre des termes à l'intérieur d'un document mais peut changer l'ordre entre documents de longueurs différentes (system en D2 contre model en D3).
- scikit-learn donne des valeurs différentes (3,3863 contre 0,6021 pour *model* en D4) : le TF brut est identique, l'écart vient de l'IDF (logarithme népérien et décalage +1 avec `smooth_idf=False`). On retrouve l'IDF-1 du cours par (idf_sk − 1) / ln(10).
