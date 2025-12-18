import asyncio
import pickle
import torch
import torch.nn as nn
import numpy as np
import random
from playwright.async_api import async_playwright

# ==========================================================
# 1. CONFIGURAÇÃO E MODELO (Idêntico ao seu treino)
# ==========================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class MouseLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.25):
        super(MouseLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, 
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        out = self.relu(self.fc1(last_hidden))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.dropout(out)
        out = self.fc3(out)
        return out

# ==========================================================
# 2. CARREGAMENTO DOS ARTEFATOS
# ==========================================================

print("📦 Carregando modelo e scalers...")
with open('dataset_processed.pkl', 'rb') as f:
    dataset_artifacts = pickle.load(f)

scaler_X = dataset_artifacts['scaler_X']
scaler_y = dataset_artifacts['scaler_y']

# Recriar modelo com mesmos parâmetros do treino
model = MouseLSTM(input_size=8, hidden_size=128, num_layers=2, output_size=2).to(DEVICE)
model.load_state_dict(torch.load('best_model.pth', map_location=DEVICE))
model.eval()
print("✅ Modelo carregado!")

# ==========================================================
# 3. GERADOR DE TRAJETÓRIA HÍBRIDO (LSTM + HEURÍSTICA)
# ==========================================================

def gerar_caminho_humano(start_pos, end_pos, steps=60):
    """
    Gera uma trajetória usando o LSTM, mas guiada para o destino.
    O LSTM dá a "forma" humana, a heurística garante que chegue no alvo.
    """
    path = [start_pos]
    current_pos = np.array(start_pos, dtype=float)
    target_pos = np.array(end_pos, dtype=float)
    
    # Histórico fictício inicial (20 passos parados no start)
    # Precisamos de 8 features: x, y, vx, vy, speed, acc, angle, dist
    # Inicializamos tudo com zeros, exceto x e y
    history = np.zeros((20, 8)) 
    history[:, 0] = start_pos[0] # x
    history[:, 1] = start_pos[1] # y
    
    for i in range(steps):
        # 1. Preparar input para o modelo
        # Normalizar o histórico usando o scaler do treino
        hist_reshaped = history.reshape(-1, 8) # (20, 8)
        hist_norm = scaler_X.transform(hist_reshaped)
        input_tensor = torch.FloatTensor(hist_norm).unsqueeze(0).to(DEVICE) # (1, 20, 8)
        
        # 2. Predição do LSTM (Onde um humano iria agora?)
        with torch.no_grad():
            prediction_norm = model(input_tensor).cpu().numpy()
        
        prediction = scaler_y.inverse_transform(prediction_norm)[0] # (next_x, next_y)
        
        # 3. Aplicar "Gravidade" do Alvo
        # O modelo sozinho pode vagar. Nós misturamos a predição com a direção do alvo.
        lstm_delta = prediction - current_pos
        
        # Vetor direto para o alvo
        vec_to_target = target_pos - current_pos
        dist_remaining = np.linalg.norm(vec_to_target)
        
        if dist_remaining < 5:
            break # Chegou
            
        # Quanto mais perto, mais força para o alvo (para garantir o clique)
        guidance_strength = 0.1 + (i / steps) * 0.5 
        
        # Movimento final = (Movimento LSTM * (1-força)) + (Movimento Reto * força)
        # Isso preserva o "tremor" do LSTM mas força a direção
        move_step = (lstm_delta * (1 - guidance_strength)) + (vec_to_target / (steps - i) * guidance_strength)
        
        next_pos = current_pos + move_step
        
        # Adicionar ruído extra muito sutil (micro-tremores humanos)
        next_pos += np.random.normal(0, 0.5, 2)

        path.append(next_pos)
        
        # 4. Atualizar histórico para a próxima iteração
        # Calcular features simples baseadas no movimento atual
        dx, dy = move_step
        vel = np.sqrt(dx**2 + dy**2)
        acc = vel - history[-1, 4] # speed anterior
        angle = np.arctan2(dy, dx)
        
        new_row = np.array([
            next_pos[0], next_pos[1], # x, y
            dx, dy,                   # vx, vy (simplificado sem dt)
            vel,                      # speed
            acc,                      # acceleration
            angle,                    # angle
            vel                       # distance (approx)
        ])
        
        # Deslocar histórico: remove o primeiro, adiciona o novo no fim
        history = np.roll(history, -1, axis=0)
        history[-1] = new_row
        current_pos = next_pos

    # Forçar o último ponto a ser exatamente o alvo (para o clique não falhar)
    path.append(target_pos)
    return path

# ==========================================================
# 4. EXECUTOR CDP (PLAYWRIGHT)
# ==========================================================

# Variável global para rastrear a última posição do mouse
last_mouse_position = [100, 100]

async def stealth_click(page, selector, timeout=10000):
    # 1. Achar onde está o elemento (com timeout)
    try:
        # Primeiro esperar o elemento aparecer
        locator = page.locator(selector)
        await locator.first.wait_for(timeout=timeout, state='visible')
        
        # Pegar o primeiro elemento (de cima para baixo) e scrollar se necessário
        first_element = locator.first
        await first_element.scroll_into_view_if_needed()
        
        box = await first_element.bounding_box()
        if not box:
            print(f"❌ Elemento {selector} não encontrado ou não visível")
            return False
    except Exception as e:
        print(f"⏱️ Timeout! Elemento '{selector}' não encontrado em {timeout/1000}s")
        return False

    target_x = box['x'] + box['width'] / 2
    target_y = box['y'] + box['height'] / 2
    
    # Usar a última posição conhecida do mouse
    global last_mouse_position
    start_x, start_y = last_mouse_position
    
    print(f"🖱️ Gerando trajetória humana de ({start_x:.1f}, {start_y:.1f}) para ({target_x:.1f}, {target_y:.1f})...")
    
    # 2. Gerar caminho com IA
    path = gerar_caminho_humano((start_x, start_y), (target_x, target_y))
    
    # 3. Conectar ao CDP (Low Level)
    client = await page.context.new_cdp_session(page)
    
    # 4. Executar movimento
    for point in path:
        x, y = point
        await client.send('Input.dispatchMouseEvent', {
            'type': 'mouseMoved',
            'x': x,
            'y': y
        })
        # Atualizar cursor visual via JavaScript (CDP não dispara eventos DOM normalmente)
        await page.evaluate(f'''
            () => {{
                const cursor = document.querySelector('div[data-ai-cursor="true"]');
                if (cursor) {{
                    cursor.style.left = '{x}px';
                    cursor.style.top = '{y}px';
                }}
            }}
        ''')
        # Pausa variável para simular processamento humano
        # O LSTM aprendeu o tempo, mas aqui simulamos a latência do evento
        await asyncio.sleep(random.uniform(0.005, 0.015))
        
    print("✅ Chegou no alvo via IA. Clicando...")
    
    # Efeito visual de clique (verde)
    await page.evaluate('''
        () => {
            const cursor = document.querySelector('div[data-ai-cursor="true"]');
            if (cursor) {
                cursor.style.backgroundColor = 'rgba(0, 255, 0, 0.9)';
                cursor.style.transform = 'translate(-50%, -50%) scale(1.3)';
                cursor.style.boxShadow = '0 0 20px rgba(0, 255, 0, 0.8)';
            }
        }
    ''')
    
    # 5. Clicar (também via CDP para consistência)
    await client.send('Input.dispatchMouseEvent', {
        'type': 'mousePressed',
        'x': target_x,
        'y': target_y,
        'button': 'left',
        'clickCount': 1
    })
    await asyncio.sleep(random.uniform(0.05, 0.15)) # Tempo segurando o clique
    await client.send('Input.dispatchMouseEvent', {
        'type': 'mouseReleased',
        'x': target_x,
        'y': target_y,
        'button': 'left',
        'clickCount': 1
    })
    
    # Voltar cursor ao normal (pode falhar se a página navegar)
    try:
        await page.evaluate('''
            () => {
                const cursor = document.querySelector('div[data-ai-cursor="true"]');
                if (cursor) {
                    cursor.style.backgroundColor = 'rgba(255, 0, 0, 0.7)';
                    cursor.style.transform = 'translate(-50%, -50%) scale(1)';
                    cursor.style.boxShadow = '0 0 10px rgba(255, 0, 0, 0.5)';
                }
            }
        ''')
    except:
        pass  # Ignorar se a página já navegou
    
    # Atualizar a última posição do mouse para o próximo movimento
    last_mouse_position[0] = target_x
    last_mouse_position[1] = target_y
    
    return True

async def add_visual_cursor(page, initial_x=100, initial_y=100):
    """
    Injeta um CSS e JS na página para criar um 'cursor fantasma'
    que segue os eventos de mouse reais ou simulados pelo CDP.
    """
    await page.evaluate(f"""
        () => {{
            // Remover cursor antigo se existir
            const oldCursor = document.querySelector('div[data-ai-cursor="true"]');
            if (oldCursor) {{
                oldCursor.remove();
            }}
            
            // 1. Criar a bolinha (O Cursor)
            const cursor = document.createElement('div');
            cursor.setAttribute('data-ai-cursor', 'true'); // ID para encontrar depois
            cursor.style.width = '30px';
            cursor.style.height = '30px';
            cursor.style.backgroundColor = 'rgba(255, 0, 0, 0.8)'; // Vermelho mais opaco
            cursor.style.borderRadius = '50%';
            cursor.style.border = '3px solid rgba(255, 255, 255, 0.9)'; // Borda branca
            cursor.style.position = 'fixed'; // Fixed para seguir a tela, não o scroll
            cursor.style.zIndex = '2147483647'; // Máximo z-index possível
            cursor.style.pointerEvents = 'none'; // CRUCIAL: O mouse clica "através" da bolinha
            cursor.style.transition = 'none'; // Sem transição para seguir o CDP em tempo real
            cursor.style.transform = 'translate(-50%, -50%)'; // Centralizar no ponto exato
            cursor.style.boxShadow = '0 0 15px rgba(255, 0, 0, 0.8), inset 0 0 10px rgba(255, 255, 255, 0.3)'; // Brilho para visibilidade
            cursor.style.left = '{initial_x}px'; // Posição inicial (da última posição conhecida)
            cursor.style.top = '{initial_y}px'; // Posição inicial (da última posição conhecida)
            
            // Adicionar ao corpo da página
            document.body.appendChild(cursor);
            
            console.log('🔴 Cursor AI injetado/reinjetado com sucesso!');
        }}
    """)
    print(f"🔴 Cursor visual injetado na posição ({initial_x:.1f}, {initial_y:.1f})!")

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()
        
        print("🌐 Acessando site de teste...")
        await page.goto('https://www.amazon.com.br/ref=nav_logo') 
        
        # Injetar cursor visual
        await add_visual_cursor(page)
        
        await asyncio.sleep(2)
        
        print("\n" + "="*60)
        print("🤖 BOT DE CLIQUE AUTOMÁTICO COM IA")
        print("="*60)
        print("Digite o texto que deseja procurar e clicar.")
        print("Digite 'sair' para encerrar o bot.\n")
        
        # Loop infinito para inputs do usuário
        while True:
            # Usar asyncio para não bloquear o event loop
            texto = await asyncio.to_thread(input, "🔍 Digite o texto para procurar (ou 'sair'): ")
            
            if texto.lower() in ['sair', 'exit', 'quit']:
                print("👋 Encerrando bot...")
                break
            
            if not texto.strip():
                print("⚠️ Texto vazio! Digite algo para procurar.\n")
                continue
            
            # Criar seletor com o texto
            selector = f'text="{texto}"'
            
            print(f"🎯 Procurando '{texto}' (timeout: 10s)...")
            
            try:
                sucesso = await stealth_click(page, selector, timeout=10000)
                if sucesso:
                    print(f"✅ Clique realizado em '{texto}' com sucesso!\n")
                    await asyncio.sleep(1)  # Pequena pausa após clicar
                    # Re-injetar cursor se a página navegou, usando a última posição conhecida
                    try:
                        await add_visual_cursor(page, last_mouse_position[0], last_mouse_position[1])
                    except:
                        pass
                else:
                    print(f"❌ Não foi possível clicar em '{texto}'.\n")
            except Exception as e:
                print(f"❌ Erro ao tentar clicar: {e}\n")
        
        await browser.close()

if __name__ == '__main__':
    asyncio.run(main())