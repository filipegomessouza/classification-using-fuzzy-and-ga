# Classificador Fuzzy Otimizado por Algoritmo Genético — Dataset IRIS

Classificador baseado em lógica fuzzy cujos parâmetros são otimizados por um algoritmo genético de codificação real (RCGA), aplicado ao dataset IRIS.

---

## Objetivo

Classificar automaticamente flores da espécie *Iris* em três classes, **Setosa**, **Versicolor** e **Virginica**, a partir de quatro atributos, utilizando um sistema de inferência fuzzy cujos parâmetros são otimizados por um algoritmo genético.

---

## Dataset IRIS

O *Iris* é um dos conjuntos de dados mais utilizados em aprendizado de máquina, introduzido por Ronald Fisher em 1936.

| Propriedade | Valor |
|---|---|
| Amostras | 150 |
| Atributos | 4 (comprimento e largura de sépala e pétala, em cm) |
| Classes | 3 (*Iris setosa*, *Iris versicolor*, *Iris virginica*) |
| Balanceamento | 50 amostras por classe |

Os atributos são normalizados para o intervalo [0, 1] com normalização min-max, pois as funções de pertinência fuzzy são definidas nesse universo.

---

## Abordagem

### 1. Pré-processamento

Os quatro atributos do dataset são normalizados para o intervalo [0, 1] via `MinMaxScaler`, tornando-os compatíveis com o universo das funções de pertinência fuzzy.

### 2. Classificador Fuzzy

O classificador é parametrizado por um vetor **W = [w1, w2, w3, w4]**, onde cada `wi ∈ [0, 1]` define o **ponto médio** da função de pertinência triangular do atributo `xi`.

Para cada atributo são criados **três conjuntos fuzzy** com funções triangulares:

| Conjunto | Forma | Descrição |
|---|---|---|
| SHORT  | triângulo (0, 0, wi)  | valores considerados pequenos |
| MIDDLE | triângulo (0, wi, 1)  | valores considerados intermediários |
| LONG   | triângulo (wi, 1, 1)  | valores considerados grandes |

O pico de MIDDLE posicionado em `wi` controla onde a fronteira entre "SHORT" e "LONG" é estabelecida para aquele atributo. O algoritmo genético otimiza esses quatro pontos.

### 3. Regras Fuzzy

O sistema de inferência utiliza **três regras**, uma por classe. A classe predita é aquela que obtém o **maior grau de ativação** entre as três.

#### Regra 1 — Setosa

> SE `x3` for SHORT ou MIDDLE **E** `x4` for SHORT, **ENTÃO** a classe é *Setosa*.

#### Regra 2 — Versicolor

> SE `[x1 for SHORT ou LONG] E [x2 for MIDDLE ou LONG] E [x3 for MIDDLE ou LONG] E [x4 for MIDDLE]`
> **OU**
> SE `[x1 for MIDDLE] E [x2 for SHORT ou MIDDLE] E [x3 for SHORT] E [x4 for LONG]`,
> **ENTÃO** a classe é *Versicolor*.

#### Regra 3 — Virginica

> SE `x2` for SHORT ou MIDDLE **E** `x3` for LONG **E** `x4` for LONG, **ENTÃO** a classe é *Virginica*.

### 4. Otimização com Algoritmo Genético

O GA busca o vetor W que maximiza a acurácia de classificação. Como o GA padrão minimiza a função objetivo, utiliza-se o negativo da acurácia como fitness.

#### Parâmetros do GA

| Parâmetro | Valor | Descrição |
|---|---|---|
| Dimensão do indivíduo | 4 | Um `wi` por atributo |
| Tamanho da população | 20 | Indivíduos por geração |
| Gerações | 10 | Iterações máximas |
| Probabilidade de mutação | 0,05 | Por gene |
| Limites | [min(x), max(x)] | Intervalo pós-normalização |

#### Operadores evolutivos

- **Crossover aritmético**: cada filho é uma combinação linear convexa de dois pais, com coeficiente α escolhido aleatoriamente por filho. Garante que os filhos permaneçam no intervalo dos pais.
- **Mutação gaussiana**: adiciona ruído Gaussiano com média 0 e desvio padrão 0,1 a cada gene com probabilidade `prob_mut`. Os valores são recortados (*clipping*) para o intervalo [0, 1].

### 5. Experimentos

São realizadas **10 execuções independentes** do GA. Em cada execução, uma nova população inicial é gerada aleatoriamente, e o GA evolui por 10 gerações. A variação entre execuções permite estimar a **estabilidade do método** via média e desvio padrão da acurácia.

---

## Estrutura do Projeto

```
.
├── main.py                          # Ponto de entrada: executa os experimentos e salva os gráficos
├── requirements.txt
├── src/
│   ├── fuzzy_classifier.py          # Classe FuzzyClassifier
│   ├── genetic_algorithm.py         # Classe GeneticAlgorithm (RCGA)
│   └── runner.py                    # Classe Runner (orquestra as execuções)
├── notebook/
│   └── fuzzy_ga_classifier.ipynb    # Notebook explicativo e autocontido
└── graphics/
    ├── membership_functions.png      # Funções de pertinência da melhor solução
    ├── confusion_matrix.png          # Matriz de confusão da melhor solução
    └── best_fitnesses.png            # Curvas de convergência por execução
```

### Responsabilidades das classes

| Classe | Arquivo | Responsabilidade |
|---|---|---|
| `FuzzyClassifier` | `src/fuzzy_classifier.py` | Define as funções de pertinência, calcula graus de pertencimento, aplica as regras fuzzy e computa a acurácia |
| `GeneticAlgorithm` | `src/genetic_algorithm.py` | Estende `RCGA` com crossover aritmético e mutação gaussiana; minimiza o negativo da acurácia |
| `Runner` | `src/runner.py` | Orquestra N execuções do GA, registra histórico de fitness e identifica o melhor indivíduo global |

---

## Instalação e Execução

```bash
pip install -r requirements.txt
python main.py
```

O notebook `notebook/fuzzy_ga_classifier.ipynb` é autocontido e pode ser executado independentemente em qualquer ambiente Jupyter.

---

## Dependências Principais

| Biblioteca | Uso |
|---|---|
| `scikit-fuzzy` | Funções de pertinência triangulares e interpolação |
| `scikit-opt` | Implementação base do RCGA |
| `scikit-learn` | Carregamento do dataset IRIS, normalização e matriz de confusão |
| `numpy` | Operações vetoriais nas regras fuzzy |
| `pandas` | Consolidação dos resultados |
| `matplotlib` / `seaborn` | Visualizações |

---

## Resultados

### Tabela de Resultados — 10 execuções independentes

| Métrica | Valor |
|---|---|
| Média da acurácia | 0.945333 |
| Desvio padrão | 0.018086 |
| Melhor acurácia | 0.966667 |

### Funções de Pertinência da Melhor Solução

Funções triangulares SHORT, MIDDLE e LONG dos 4 atributos para o vetor W otimizado pelo GA.

![Funções de Pertinência](graphics/membership_functions.png)

### Matriz de Confusão da Melhor Solução

![Matriz de Confusão](graphics/confusion_matrix.png)

### Curva de Convergência do GA

Evolução acumulada da melhor acurácia por geração em cada uma das 10 execuções.

![Curvas de Convergência](graphics/best_fitnesses.png)

