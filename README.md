# Classificação de Texto com Redes Neurais — Keras & TensorFlow

Atividade ponderada da disciplina de Redes Neurais. O projeto implementa modelos de classificação binária de texto utilizando Keras e TensorFlow, seguindo o tutorial oficial do TensorFlow e aplicando o aprendizado em um dataset real em português.

---

## Objetivos

- Implementar uma rede neural para classificação de texto seguindo o [tutorial oficial do TensorFlow](https://www.tensorflow.org/tutorials/keras/text_classification?hl=pt-br)
- Adaptar o modelo para classificação binária de "recomendação para um amigo" usando o dataset de avaliações da B2W
- Exportar o modelo treinado com `pickle` e criar uma função de classificação reutilizável
- **Ir além:** Analisar a performance do modelo por categoria de produto e realizar análise de explicabilidade

---

## Estrutura do Projeto

```
├── Ponderada_RedesNeurais_Final.ipynb   # Notebook principal
├── modelo_imdb.pkl                      # Modelo IMDB exportado
├── modelo_b2w.pkl                       # Modelo B2W exportado
├── b2w_com_predicoes.csv                # Dataset B2W com predições e confiança
└── README.md
```

---

## Datasets

| Dataset | Descrição | Tamanho |
|---------|-----------|---------|
| [IMDB](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/imdb) | Avaliações de filmes em inglês (positiva/negativa) | 50.000 avaliações |
| [B2W Reviews](https://github.com/americanas-tech/b2w-reviews01) | Avaliações de produtos em português (recomenda/não recomenda) | 132.373 avaliações |

---

## Arquitetura do Modelo

Ambos os modelos utilizam a mesma arquitetura sequencial:

```
Embedding(vocab_size, 16)
       ↓
GlobalAveragePooling1D
       ↓
Dense(16, activation='relu')
       ↓
Dense(1, activation='sigmoid')
```

| Camada | Parâmetros | Função |
|--------|-----------|--------|
| Embedding | 160.000 | Transforma palavras em vetores de 16 dimensões |
| GlobalAveragePooling1D | 0 | Resume a sequência em um único vetor |
| Dense(16, relu) | 272 | Aprende padrões complexos |
| Dense(1, sigmoid) | 17 | Produz probabilidade entre 0 e 1 |

**Total: 160.289 parâmetros treináveis**

---

## Resultados

### Modelo IMDB
| Métrica | Valor |
|---------|-------|
| Acurácia no teste | ~87,85% |
| Épocas de treino | 40 |

### Modelo B2W
| Métrica | Valor |
|---------|-------|
| Acurácia no teste (balanceado) | ~90% |
| Acurácia no dataset completo | ~90,78% |
| Épocas de treino | 40 |

---

## Ir Além: Análise por Categoria e Explicabilidade

### Performance por Categoria
O modelo foi avaliado em cada categoria de produto do dataset B2W. As categorias com vocabulário emocional claro performam melhor:

| Categoria | Acurácia |
|-----------|----------|
| Livros | 92,4% ✅ |
| Malas e Acessórios | 91,9% ✅ |
| Eletroportáteis | 91,7% ✅ |
| Linha Industrial | 83,5% 🔴 |

### Explicabilidade

Análise das palavras mais influentes no modelo:

**Palavras que indicam RECOMENDARIA:** `excelente`, `ótimo`, `adorei`, `perfeito`, `satisfeito`

**Palavras que indicam NÃO RECOMENDARIA:** `péssima`, `ruim`, `horrível`, `devolução`, `porcaria`

A diferença de performance entre Livros e Linha Industrial se explica por:
- **Volume:** Livros tem 4.031 avaliações vs 109 da Linha Industrial
- **Vocabulário:** Leitores usam linguagem emocional e expressiva; compradores industriais usam linguagem técnica e ambígua

---

## Como Executar

1. Abra o notebook `Ponderada_RedesNeurais_Final.ipynb` no Google Colab ou Jupyter
2. Execute todas as células em ordem (**Runtime → Run All** no Colab)
3. O notebook irá baixar os datasets automaticamente, treinar os modelos e gerar os arquivos de saída

**Dependências:**
```
tensorflow >= 2.x
keras
numpy
pandas
matplotlib
scikit-learn
pickle
```

---

## Referências

- [Tutorial TensorFlow — Classificação de Texto](https://www.tensorflow.org/tutorials/keras/text_classification?hl=pt-br)
- [Dataset B2W Reviews](https://github.com/americanas-tech/b2w-reviews01)
