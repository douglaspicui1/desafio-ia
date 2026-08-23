# README Técnico: Monitoramento Inteligente e Softsensors

Prova de conceito para o Desafio de IA Industrial: um pipeline de extração de atributos vibro-acústicos para classificação de falhas em motores de indução (Módulo 1) e um softsensor de temperatura (Módulo 2).

## 1. Escolhas Técnicas e Arquiteturais

- **Stack:** Python, com `numpy`/`scipy.fft` para processamento de sinal, `pandas` para manipulação tabular e `scikit-learn` para modelagem. Random Forest e SVM foram escolhidos por serem interpretáveis (importante para validação por especialistas de manutenção) e leves o suficiente para eventual deploy em edge, sem exigir GPU ou grandes volumes de dados de treino — relevante dado que o dataset disponível é pequeno (16 arquivos).
- **Feature Engineering:** cada arquivo (10 s a 42 kHz) foi dividido em janelas de 1 segundo, gerando resolução espectral de 1 Hz. Para cada janela, foram extraídas estatísticas no domínio do tempo (RMS, curtose, assimetria, pico a pico) e amplitudes espectrais via *Order Tracking* nas frequências 1×, 2× e 3× da rotação nominal (busca com tolerância de ±3 Hz, para absorver o escorregamento *slip* do motor). Essa tolerância **mitiga parcialmente** a variação da frequência real de rotação sob carga, mas não a elimina — ponto retomado na análise de resultados.
- **Validação:** `StratifiedGroupKFold` (Módulo 1) e `GroupKFold` (Módulo 2), sempre agrupando por arquivo de origem. Isso impede que janelas do mesmo arquivo apareçam simultaneamente em treino e teste (*data leakage*), forçando o modelo a ser avaliado em condições operacionais (velocidade × carga) não vistas no treino — o teste mais rigoroso possível dado o volume de dados disponível.

## 2. Análise Crítica dos Resultados

**Classificação de falhas (Módulo 1).** Random Forest atingiu 33% de acurácia (F1-macro 0.32) e SVM 26% (F1-macro 0.26). Ambos os modelos identificaram a classe Saudável (H_H) quase perfeitamente (recall ≈1.00), mas tiveram desempenho próximo do acaso nas três classes de falha (B_R, R_M, R_U). A matriz de confusão indica que o gargalo não é a capacidade dos algoritmos, e sim a estrutura do dataset: com apenas 4 arquivos por classe (uma combinação de velocidade/carga cada), o teste out-of-fold obriga o modelo a generalizar para uma condição operacional inteiramente nova a cada rodada — um cenário de poucos dados em que a tolerância de ±3 Hz do Order Tracking nem sempre acompanha o deslocamento real do pico espectral sob carga, fazendo os três defeitos de rotor (fisicamente próximos entre si) se confundirem.

**Trade-off em manutenção preditiva.** F1-macro e recall por classe são mais informativos que acurácia simples porque tratam todas as classes com peso igual — importante aqui, já que a classe saudável dominaria a métrica sozinha se pesada por acurácia global. Em produção, o limiar de decisão deveria priorizar recall nas classes de falha: um Falso Negativo permite uma quebra não programada, enquanto um Falso Positivo custa apenas uma inspeção extra.

**Softsensor de temperatura (Módulo 2).** Após otimização via `RandomizedSearchCV` (`n_estimators=50`, `max_depth=10`), o modelo obteve MAE de 1.54 °C e RMSE de 2.17 °C, mas **R² = -0.49** — pior do que simplesmente prever a média da temperatura de treino. Isso tem uma explicação estrutural: como a temperatura varia lentamente, ela é praticamente constante dentro de um mesmo arquivo (10 s), e a variação real ocorre *entre* arquivos, conforme a condição de operação. Como a validação isola arquivos inteiros, o modelo precisa inferir o patamar absoluto de temperatura de um arquivo nunca visto a partir de estatísticas vibro-acústicas instantâneas, que carregam pouca informação sobre esse patamar. O MAE baixo não deve ser lido como sucesso: ele reflete que a faixa de temperaturas do dataset é estreita, não que o modelo captura a relação causal esperada.

## 3. Evolução para Produção (Roadmap)

- **Streaming e concept drift:** migração de processamento em batch para ingestão contínua orientada a eventos (MQTT/Kafka) com janelas deslizantes. Desgaste mecânico e variações de lubrificação deslocam o baseline do ativo ao longo do tempo; o sistema precisaria monitorar continuamente a distribuição das features de entrada para sinalizar esse deslocamento.
- **Feature engineering clássica vs. Deep Learning end-to-end:** redes aplicadas diretamente sobre espectrogramas se justificam com grande volume de dados e padrões não lineares difíceis de expressar manualmente. Com poucos dados e necessidade de interpretabilidade, como neste projeto, features supervisionadas continuam vantajosas: mais baratas de rodar, mais fáceis de auditar.
- **Edge deploy (bônus):** Random Forest e SVM com poucas features têm footprint de memória e latência de inferência baixos, compatíveis com controladores industriais. O principal custo de borda não é o modelo, e sim manter a extração de features (FFT) rodando em tempo real com hardware limitado.

## 4. Bônus: Softsensors em Ambiente Industrial

- **Quando substituir um sensor físico:** faz sentido em pontos de difícil acesso, alta vibração/temperatura, ou onde a calibração periódica do sensor físico é cara — desde que exista uma variável correlacionada e barata de medir (aqui, vibração e acústica) que sirva de proxy.
- **Monitoramento de drift e gatilhos de retreinamento:** em produção, acompanhar (a) a distribuição das features de entrada frente à distribuição vista em treino (ex.: distância estatística tipo PSI ou KS-test) e (b) o erro residual do softsensor quando uma leitura real do sensor físico estiver disponível para comparação pontual. Um retreinamento seria disparado quando esse desvio ultrapassar um limiar definido, ou em intervalo fixo de manutenção preventiva.

## 5. Bônus: Metaheurísticas e Otimização Avançada

- **Onde se sobressaem:** problemas com múltiplos objetivos conflitantes e superfícies de busca não convexas, por exemplo, otimizar simultaneamente custo e tempo de parada no planejamento de manutenção de uma frota de motores, ou ajustar setpoints operacionais multiobjetivo (eficiência energética vs. desgaste mecânico). PSO e Algoritmos Genéticos lidam bem com esse tipo de espaço.
- **Quando são *overkill*:** para a sintonia de hiperparâmetros de um único modelo supervisionado, como a Random Forest usada no Módulo 2, Bayesian Optimization (Optuna) ou mesmo Randomized/Grid Search (usado aqui) convergem mais rápido e com menos avaliações, porque o espaço de busca é bem menor e mais estruturado do que um problema multiobjetivo real.

---

## Instruções de Reprodução

1. Clone o repositório.
2. Python 3.10+.
3. `pip install -r requirements.txt`
4. Coloque os 16 arquivos `.csv` originais em `data/raw/`.
5. Execute, na pasta `notebooks/`, primeiro `01_Classificacao_Falhas.ipynb` e depois `02_Softsensor_Temperatura.ipynb`.
