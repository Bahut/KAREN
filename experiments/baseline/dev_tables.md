| model | best config | dev macro F1 | dev micro F1 | dev weighted F1 | dev hamming | dev subset acc | fit s |
|---|---|---|---|---|---|---|---|
| dummy | minimal, word_1, max_features=20000,  per_label thr, fallback=False | 0.0755 | 0.0806 | 0.2012 | 0.9580 | 0.0000 | 2.09 |
| nb | minimal, word12_char25, max_features=20000, {'alpha': 0.1} per_label thr, fallback=False | 0.4371 | 0.5115 | 0.5182 | 0.0462 | 0.2905 | 0.99 |
| logreg | extended, word12_char25, max_features=20000, {'C': 1.0} per_label thr, fallback=False | 0.5280 | 0.5729 | 0.5783 | 0.0414 | 0.3491 | 25.55 |
| svm | extended, word12_char25, max_features=none, {'C': 0.05} per_label thr, fallback=False | 0.5308 | 0.5799 | 0.5810 | 0.0402 | 0.3551 | 7.54 |

| preprocessing | nb | logreg | svm |
|---|---|---|---|
| minimal | 0.4371 | 0.5192 | 0.5252 |
| extended | 0.4201 | 0.5280 | 0.5308 |

| features | nb | logreg | svm |
|---|---|---|---|
| word_1 | 0.3072 | 0.5135 | 0.5235 |
| word_12 | 0.3901 | 0.5051 | 0.5182 |
| char_25 | 0.4172 | 0.5105 | 0.5223 |
| word12_char25 | 0.4371 | 0.5280 | 0.5308 |

| max_features | nb | logreg | svm |
|---|---|---|---|
| 20000 | 0.4371 | 0.5280 | 0.5303 |
| 0 | 0.3779 | 0.5253 | 0.5308 |

| threshold_mode | nb | logreg | svm |
|---|---|---|---|
| global | 0.4159 | 0.4642 | 0.4934 |
| per_label | 0.4371 | 0.5280 | 0.5308 |

| fallback | nb | logreg | svm |
|---|---|---|---|
| False | 0.4371 | 0.5280 | 0.5308 |
| True | 0.4309 | 0.5127 | 0.5283 |
