# 🖱️ Mouse LSTM - Automação Web com Movimentos Humanos

Bot de automação web que utiliza **LSTM (Long Short-Term Memory)** para gerar trajetórias de mouse realistas, simulando comportamento humano para evitar detecção por sistemas anti-bot.

---

## 📋 Descrição

Este projeto combina Deep Learning e automação web para criar movimentos de mouse indistinguíveis de humanos reais. O modelo LSTM aprende padrões naturais de movimento (aceleração, curvas, micro-tremores) e os reproduz durante a navegação automatizada.

### Características Principais

- ✅ **Movimentos Orgânicos**: LSTM treinado com dados reais de mouse
- ✅ **Sistema Híbrido**: Combina IA + heurísticas para precisão no alvo
- ✅ **CDP Low-Level**: Usa Chrome DevTools Protocol para máxima fidelidade
- ✅ **Cursor Visual**: Feedback visual em tempo real dos movimentos
- ✅ **Interface Interativa**: Busca e clica em elementos por texto

---

## 🚀 Instalação

### Pré-requisitos

- Python 3.8+
- [uv](https://github.com/astral-sh/uv) (gerenciador de pacotes)

### Passos

1. **Clone o repositório**
   ```bash
   git clone <seu-repositorio>
   cd modelo_lstm_puc
   ```

2. **Instale as dependências com uv**
   ```bash
   uv sync
   ```

3. **Configure o Playwright**
   ```bash
   uv run playwright install chromium
   ```

4. **Certifique-se de ter os arquivos do modelo**
   - `best_model.pth` - Pesos do modelo LSTM treinado
   - `dataset_processed.pkl` - Scalers para normalização

---

## 🎮 Como Usar

### Execução Básica

```bash
uv run python main.py
```

### Fluxo de Uso

1. O bot abrirá o navegador (por padrão na Amazon)
2. Um cursor vermelho visual será exibido
3. Digite o texto do elemento que deseja clicar
4. O bot irá:
   - Localizar o elemento na página
   - Gerar uma trajetória humana até ele
   - Clicar com timing realista
5. Digite `sair` para encerrar

### Exemplo de Sessão

```
🔍 Digite o texto para procurar: Livros
🎯 Procurando 'Livros' (timeout: 10s)...
🖱️ Gerando trajetória humana de (100.0, 100.0) para (523.5, 145.2)...
✅ Chegou no alvo via IA. Clicando...
✅ Clique realizado em 'Livros' com sucesso!
```

---

## 🧠 Arquitetura do Modelo

### LSTM Neural Network

```
Entrada (8 features) → LSTM(128, 2 layers) → FC(64) → FC(32) → Saída (x, y)
```

**Features utilizadas:**
- Posição (x, y)
- Velocidade (vx, vy)
- Speed, Acceleration
- Angle, Distance

**Treinamento:**
- Dropout: 25%
- Sequência: 20 timesteps
- Normalização: StandardScaler

### Sistema Híbrido

```python
movimento_final = (LSTM_delta × (1 - força)) + (vetor_alvo × força)
```

O sistema equilibra:
- **LSTM**: Dá a "forma" humana (curvas, tremores)
- **Heurística**: Garante chegada no destino
- **Força variável**: Aumenta conforme aproxima do alvo

---

## 📁 Estrutura do Projeto

```
modelo_lstm_puc/
├── main.py                    # Script principal do bot
├── best_model.pth            # Modelo LSTM treinado
├── dataset_processed.pkl     # Scalers de normalização
├── pyproject.toml            # Configuração do projeto
├── notebook/
│   └── Mouse_Dynamics.ipynb  # Treinamento e análise
└── README.md                 # Documentação
```

---

## ⚙️ Configurações

### Alterar Site Inicial

Edite a linha 193 em [main.py](main.py#L193):

```python
await page.goto('https://seusite.com')
```

### Ajustar Suavidade do Movimento

Modifique os parâmetros em [main.py](main.py#L64):

```python
path = gerar_caminho_humano((start_x, start_y), (target_x, target_y), steps=60)
```

- `steps` menor = movimento mais rápido
- `steps` maior = movimento mais suave

### Timeout de Busca

Ajuste em [main.py](main.py#L153):

```python
await locator.first.wait_for(timeout=10000, state='visible')
```

---

## 🔧 Dependências Principais

- **PyTorch**: Framework de Deep Learning
- **Playwright**: Automação web
- **NumPy**: Manipulação numérica
- **Scikit-learn**: Normalização de dados

---

## 📊 Análise e Treinamento

O notebook [Mouse_Dynamics.ipynb](notebook/Mouse_Dynamics.ipynb) contém:

- Coleta de dados de movimentos reais
- Pré-processamento e feature engineering
- Treinamento do modelo LSTM
- Avaliação de métricas
- Visualização de trajetórias

---

## ⚠️ Limitações

- Requer `dataset_processed.pkl` para funcionar
- Modelo treinado para resoluções específicas
- Performance varia com complexidade da página
- Detecção ainda possível por heurísticas avançadas

---

## 🤝 Contribuindo

1. Fork o projeto
2. Crie uma branch (`git checkout -b feature/nova-feature`)
3. Commit suas mudanças (`git commit -m 'Adiciona nova feature'`)
4. Push para a branch (`git push origin feature/nova-feature`)
5. Abra um Pull Request

---

## 📝 Licença

Este projeto é apenas para fins educacionais e de pesquisa. Use de forma responsável e ética.

---


