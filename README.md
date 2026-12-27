# Detecção de fraude em transações com cartão de crédito

Projeto de ciência de dados para detectar transações fraudulentas em uma base real e altamente desbalanceada.

Este desafio faz parte da etapa **Detecção de Anomalias em Transações em Python** do bootcamp **Santander — Dados com Python e IA**, da **DIO - Digital Innovation One**.

## Contexto do desafio

O objetivo é construir um notebook em Python que:

- carregue e explore os dados;
- prepare as variáveis;
- treine e compare modelos de classificação;
- avalie os resultados com métricas adequadas;
- ajuste o limiar de decisão;
- explique as decisões do modelo.

A base utilizada é o [Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). Ela contém as variáveis `Time`, `Amount`, `V1` a `V28` e `Class`, em que `1` representa fraude e `0` representa uma transação normal. `Time` indica os segundos decorridos desde a primeira transação, não um horário de relógio.

As variáveis `V1` a `V28` foram obtidas por meio de PCA para preservar a privacidade. O arquivo não deve ser incluído neste repositório por exceder o limite de 100 MB do GitHub.

## Por que a acurácia não é suficiente

A base é extremamente desbalanceada: aproximadamente 99,8% das transações são normais e cerca de 0,17% são fraudes.

Nesse cenário, um modelo que classificasse todas as transações como normais teria uma acurácia próxima de 99,8%, mas não detectaria nenhuma fraude. Por isso, a avaliação deve considerar principalmente a classe positiva (`Class = 1`):

- **Recall:** proporção de fraudes reais que o modelo encontrou.
- **Precisão:** proporção de transações marcadas como fraude que eram realmente fraudulentas.
- **F1-score:** equilíbrio entre precisão e recall.
- **Curva Precision-Recall:** mais informativa que a curva ROC em dados muito desbalanceados.

## Preparação dos dados

No notebook, o fluxo executado é:

1. carregar o dataset diretamente do link público com `pandas`;
2. verificar a distribuição da variável `Class` com `value_counts(normalize=True)`;
3. criar `LogAmount = np.log1p(Amount)` para reduzir a assimetria do valor;
4. separar treino e teste com divisão estratificada, preservando a proporção de fraudes;
5. ajustar o `StandardScaler` dentro do `Pipeline`, usando somente os dados de treino, e aplicar essa transformação ao teste;
6. manter o conjunto de teste isolado até a avaliação final.

## Modelos avaliados

Os modelos comparados são:

- **Regressão Logística:** baseline simples e interpretável;
- **Random Forest:** modelo baseado em árvores com `class_weight='balanced'`;
- **XGBoost:** modelo de boosting com `scale_pos_weight` para considerar o desbalanceamento.

A comparação deve ser registrada em uma tabela com recall, precisão e F1 da classe de fraude. As métricas do modelo devem ser obtidas pela execução do notebook e não substituídas por valores estimados.

| Modelo | Acurácia | Recall (fraude) | Precisão (fraude) | F1-score (fraude) | ROC-AUC | Average Precision (AP) |
|---|---:|---:|---:|---:|---:|---:|
| Regressão Logística | 0.9752 | 0.9184 | 0.0603 | 0.1131 | 0.9711 | 0.7113 |
| Random Forest | 0.9995 | 0.7857 | 0.9059 | 0.8415 | 0.9573 | 0.8630 |
| XGBoost | 0.9992 | 0.8265 | 0.7500 | 0.7864 | 0.9825 | 0.8582 |

O modelo mais adequado não é necessariamente aquele com maior acurácia, mas aquele que encontra uma quantidade útil de fraudes sem gerar uma quantidade excessiva de falsos alertas. Nesse experimento, o Random Forest obteve o maior F1 da classe fraude (`0.8415`) e o XGBoost obteve o maior ROC-AUC (`0.9825`).

## Ajuste do modelo

O notebook organiza padronização e classificação em `Pipeline`, compara os limiares `0.5` e `0.3`, e usa `GridSearchCV` com validação cruzada estratificada, selecionando hiperparâmetros pelo recall da classe fraude. Também compara o treino original com undersampling e oversampling.

O limiar escolhido foi `0.3`. No XGBoost, ele elevou o recall de `0.8265` para `0.8469` e detectou duas fraudes adicionais (de 81 para 83), em comparação com o limiar `0.5`. Em contrapartida, os falsos positivos aumentaram de 27 para 39, a precisão caiu de `0.7500` para `0.6803` e o F1 de `0.7864` para `0.7545`. A escolha privilegia encontrar mais fraudes reais, aceitando o aumento de falsos alertas.

O `GridSearchCV` da regressão logística encontrou recall médio de validação cruzada de `0.9010` e avaliou os valores de `C = 0.01`, `0.1` e `1.0`. Na avaliação final, o modelo ajustado obteve recall `0.9184`, precisão `0.0625` e F1 `0.1171`, mostrando o custo de priorizar recall nesse caso. As estratégias amostrais foram comparadas em regressão logística, com a padronização ajustada no treino e aplicada antes do sampler dentro do pipeline:

| Estratégia | Recall (fraude) | Precisão (fraude) | F1 (fraude) |
|---|---:|---:|---:|
| Original balanceado | 0.9184 | 0.0603 | 0.1131 |
| Undersampling | 0.9184 | 0.0373 | 0.0717 |
| Oversampling SMOTE | 0.9184 | 0.0581 | 0.1093 |

O conjunto de teste não é reamostrado. Neste experimento, as três abordagens tiveram o mesmo recall arredondado, enquanto o modelo original balanceado obteve a maior precisão e F1.

## Explicabilidade

A explicação do modelo combina:

- importância das variáveis;
- análise SHAP global em uma amostra de até 500 transações do conjunto de teste;
- identificação dos fatores que aumentam ou reduzem o risco de fraude em decisões individuais;
- comparação entre os padrões globais de importância e previsões específicas.

O SHAP não altera a previsão nem demonstra causas reais de fraude; ele explica as contribuições das variáveis para a saída do modelo. No notebook, os summary plots mostram a contribuição global de `Time`, `LogAmount` e das componentes PCA para o XGBoost. Um waterfall plot explica uma fraude real detectada no limiar `0.3`, usando entradas padronizadas e exibindo a pontuação bruta do modelo (log-odds).

## Mudanças em relação à abordagem da Expert

Além do pipeline completo solicitado no desafio, este projeto também incluiu:

- substituição de `Amount` por `LogAmount = np.log1p(Amount)` antes da divisão dos dados;
- padronização dentro dos `Pipeline`;
- comparação explícita entre limiares `0.5` e `0.3`;
- `GridSearchCV` estratificado com otimização por recall;
- comparação entre os dados originais, undersampling e oversampling com SMOTE;
- gráficos ROC e Precision-Recall;
- importância das variáveis do Random Forest;
- explicação SHAP global e local (waterfall de uma fraude detectada) no XGBoost.

## Estrutura do projeto

- `README.md`: documentação do problema e dos resultados;
- [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb): notebook executado, com todo o pipeline, resultados e visualizações.

O notebook deve carregar o CSV pelo endereço público indicado acima, executar do início ao fim no Google Colab e manter todas as saídas relevantes, incluindo tabelas de métricas e curvas.

## Execução

No Google Colab:

1. Abra o notebook do projeto.
2. Execute as células pela opção **Ambiente de execução > Executar tudo**.
3. Confirme que a primeira célula lê o dataset diretamente pela URL pública.
4. Verifique se todas as métricas, gráficos e explicações são gerados sem interrupções.

As principais dependências são:

```text
pandas
numpy
scikit-learn
matplotlib
seaborn
xgboost
shap
imbalanced-learn
```

## Critérios de avaliação

Antes de publicar o projeto, conferir:

- ✅ O notebook roda do início ao fim sem células quebradas.
- ✅ O dataset é carregado pela URL e não está armazenado no repositório.
- ✅ Todas as decisões usam a métrica adequada ao desbalanceamento.
- ✅ Tabelas e curvas permanecem salvas no notebook.
- ✅ Recall, precisão e F1 da classe de fraude são apresentados.
- ✅ O limiar selecionado é explicado.
- ✅ A explicação com SHAP está registrada.
- ✅ Todos os arquivos citados no README existem.
- ✅ O repositório está público e o link enviado aponta para o repositório.
