import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. DEFINIÇÃO ESPECÍFICA POR PLANTA
# ==========================================

# --- PLANTA 1  ---
# Cenário: Zona Morta = 26%
P1_input_range = (0, 100.0)
P1_bb = {'K': 0.025, 'tau': 0.194, 'theta': 0.542, 'label': r'Caixa Preta ($\theta \approx 0.542s$)'}
# WB: K derivado de (3V / 50%) = 0.06
P1_wb = {'K': 3/(100-26),  'tau': 0.194, 'dead': 26.0,   'label': r'Caixa Branca ($ZM=26\%$)'}

# --- PLANTA 2  ---
# Cenário: Zona Morta = 40%
P2_input_range = (0, 100.0)
P2_bb = {'K': 0.0416, 'tau': 0.3459, 'theta': 0.1279, 'label': r'Caixa Preta ($K \approx 0.0416$)'}
# WB: K derivado de (3V / 60%) = 0.05
P2_wb = {'K': 3/(100-40),   'tau': 0.3459, 'dead': 40.0,    'label': r'Caixa Branca ($ZM=40\%$)'}

# --- PLANTA 3  ---
# Cenário: Zona Morta = 45% (Nova informação)
P3_input_range = (0, 100.0)
P3_bb = {'K': 0.0267, 'tau': 0.1734, 'theta': 0.0,    'label': r'Caixa Preta ($\theta=0s$)'}
# WB: Se a zona morta é 45%, a faixa útil até 100% é 55%.
# K físico ajustado para atingir 3V em 100%: K = 3.0 / 55 = 0.0545
P3_wb = {'K': 3/(100-45), 'tau': 0.1734, 'dead': 45.0,  'label': r'Caixa Branca ($ZM=45\%$)'}

# ==========================================
# 2. FUNÇÃO DE SIMULAÇÃO
# ==========================================
def simular_cenario(ax, nome_planta, range_input, bb_params, wb_params, t_final=4.0):
    
    dt = 0.005
    time = np.arange(0, t_final, dt)
    t_step = 0.5 

    u_ini, u_fim = range_input
    delta_u = u_fim - u_ini
    
    # Input PWM (Mesmo degrau para ambos)
    u_pwm = np.where(time < t_step, u_ini, u_fim)

    # --- 1. CAIXA BRANCA (Especifica) ---
    y_wb = np.zeros_like(time)
    wb_tau = wb_params['tau']
    wb_dead = wb_params['dead']
    wb_K = wb_params['K']

    # Condição Inicial WB (Estado Estacionário)
    u_eff_ini = max(0, u_ini - wb_dead)
    y_wb[0] = u_eff_ini * wb_K 

    for i in range(1, len(time)):
        # Entrada efetiva
        if u_pwm[i-1] <= wb_dead:
            u_eff = 0
        else:
            u_eff = u_pwm[i-1] - wb_dead
        
        # Euler
        dydt = (wb_K * u_eff - y_wb[i-1]) / wb_tau
        y_wb[i] = y_wb[i-1] + dydt * dt

    # --- 2. CAIXA PRETA (FOPDT) ---
    y_bb = np.zeros_like(time)
    
    # Ajuste de Ponto de Operação:
    # O modelo FOPDT linear descreve a variação (Delta Y) em relação ao ponto de operação.
    # Para comparar visualmente, somamos o Delta Y ao valor inicial físico (Y0 da WB).
    y_ref_inicial = y_wb[0]
    
    bb_K = bb_params['K']
    bb_tau = bb_params['tau']
    bb_theta = bb_params['theta']

    for i in range(len(time)):
        t_now = time[i]
        if t_now > (t_step + bb_theta):
            y_transiente = bb_K * delta_u * (1 - np.exp(-(t_now - t_step - bb_theta) / bb_tau))
            y_bb[i] = y_ref_inicial + y_transiente
        else:
            y_bb[i] = y_ref_inicial

    # --- PLOTAGEM ---
    ax.plot(time, y_bb, 'b--', linewidth=2, label=bb_params['label'])
    ax.plot(time, y_wb, 'r-', linewidth=2, label=wb_params['label'])
    ax.axvline(x=t_step, color='gray', linestyle=':', alpha=0.5)
    
    ax.set_title(f"{nome_planta}\nDegrau: {u_ini:.0f}% $\\to$ {u_fim:.0f}%", fontsize=11)
    ax.set_xlabel('Tempo (s)')
    ax.set_ylabel('Tensão (V)')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=8)
    
    # Valores Finais
    ax.text(t_final*0.6, y_wb[-1], f'WB: {y_wb[-1]:.2f}V', color='red', fontweight='bold')
    ax.text(t_final*0.6, y_bb[-1], f'BB: {y_bb[-1]:.2f}V', color='blue')

# ==========================================
# 3. EXECUÇÃO
# ==========================================

plt.rcParams.update({
    'font.size': 14,          # Fonte base bem maior
    'axes.titlesize': 16,     # Títulos maiores
    'axes.labelsize': 14,     # Eixos X e Y maiores
    'xtick.labelsize': 12,    # Números do eixo X
    'ytick.labelsize': 12,    # Números do eixo Y
    'legend.fontsize': 12,    # Legenda maior
    'lines.linewidth': 2.5,   # Linhas do gráfico mais grossas
    'grid.linewidth': 0.8,    # Grade mais visível
    'figure.figsize': (10, 6) # Tamanho (largura, altura) em polegadas
})
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

# Planta 1
simular_cenario(ax1, "Planta 1", P1_input_range, P1_bb, P1_wb)

# Planta 2
simular_cenario(ax2, "Planta 2", P2_input_range, P2_bb, P2_wb)

# Planta 3
simular_cenario(ax3, "Planta 3", P3_input_range, P3_bb, P3_wb)

plt.tight_layout()
plt.show()