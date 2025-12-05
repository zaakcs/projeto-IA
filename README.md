# 🧠 Projeto IA — Comparação de Algoritmos de Classificação

Este projeto implementa um pipeline completo de **Machine Learning** para classificar a qualidade de vinhos tintos usando o famoso **Wine Quality Dataset (UCI Machine Learning Repository)**.

A solução foi construída com foco em:
- Organização limpa e modular (padrão de projeto)
- Pré-processamento profissional com normalização
- Comparação entre diversos algoritmos
- Busca de hiperparâmetros com `GridSearchCV`
- Validação cruzada estratificada (10-fold)
- Geração automática de métricas e melhor modelo
- Salvamento dos modelos treinados para uso posterior

Ideal para estudos, apresentações, portfólio ou extensão de projetos acadêmicos.

---

## 📂 Estrutura Geral

projeto-IA/
│
├── data/ # Dataset original
│ └── winequality-red.csv
│
├── results/ # Resultados gerados automaticamente
│ ├── metrics.csv
│ ├── best_params.json
│ ├── DecisionTree_best.joblib
│ ├── KNN_best.joblib
│ ├── NaiveBayes_best.joblib
│ ├── LogisticRegression_best.joblib
│ ├── MLP_best.joblib
│ └── scaler.joblib
│
├── src/ # Código fonte principal
│ ├── preprocess.py
│ ├── models.py
│ ├── evaluation.py
│ └── train.py
│
├── requirements.txt
└── README.md

yaml
Copiar código

---

## 🚀 Objetivo do Projeto

Treinar, ajustar e comparar diferentes algoritmos de classificação para prever a qualidade do vinho com base em suas características químicas.

O sistema realiza:
- Limpeza do dataset  
- Normalização com StandardScaler  
- Execução de 5 algoritmos  
- Ajuste automático via GridSearchCV  
- Avaliação com validação cruzada 10-fold  
- Geração de métricas robustas  
- Salvamento dos resultados e modelos  

---

## 🤖 Modelos Avaliados

| Modelo                | Ajuste de Hiperparâmetros | Validação 10-fold |
|----------------------|---------------------------|--------------------|
| Decision Tree         | ✔️                         | ✔️                  |
| KNN                   | ✔️                         | ✔️                  |
| Naive Bayes (Gaussian)| ✔️                         | ✔️                  |
| Logistic Regression   | ✔️                         | ✔️                  |
| MLPClassifier (Rede Neural) | ✔️                 | ✔️                  |

Cada modelo tem seus hiperparâmetros testados automaticamente via GridSearchCV.

---

## 📊 Resultados Gerados

O script exporta automaticamente:

### 📁 `results/metrics.csv`
Tabela com:
- accuracy média e desvio padrão  
- precision, recall e f1-score (macro)  
- comparação entre cada modelo  

### 📁 `results/best_params.json`
Melhores hiperparâmetros encontrados para cada algoritmo.

### 🧠 Modelos Treinados (`*.joblib`)
Prontos para uso em produção ou testes.

### 🔧 `scaler.joblib`
Scaler treinado necessário para preparar dados futuros.

---

## ▶️ Como Executar o Projeto

### 1️⃣ Criar e ativar o ambiente virtual

```bash
python -m venv venv
venv\Scripts\activate       # Windows
# ou
source venv/bin/activate   # macOS / Linux
2️⃣ Instalar dependências
bash
Copiar código
pip install -r requirements.txt
3️⃣ Baixar e inserir o dataset
Coloque o arquivo winequality-red.csv na pasta:

kotlin
Copiar código
data/
4️⃣ Rodar o treinamento
bash
Copiar código
python src/train.py
🧪 Tecnologias utilizadas
Python 3

Scikit-learn

Pandas

NumPy

Joblib

Matplotlib / Seaborn (opcional)

📈 Possíveis Melhorias Futuras
Gráficos comparativos de métricas

Matriz de confusão para cada modelo

Notebook de explicação (Jupyter)

Geração automática de relatórios

Otimização do MLP para evitar ConvergenceWarning

Testes unitários (pytest)

👨‍💻 Jose
Projeto desenvolvido para fins acadêmicos, como parte do estudo de comparação de algoritmos de classificação aplicados ao dataset Wine Quality.