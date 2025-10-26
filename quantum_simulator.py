"""
Simulador Quântico 2D/3D - 60 FPS
==================================

Este script simula a evolução temporal de uma função de onda quântica em 2D
(com visualização 3D da densidade de probabilidade |ψ(x,y)|^2) em tempo real.

Características:
- Pacote de ondas Gaussiano inicial
- Potenciais personalizáveis em 2D (barreira, poço, oscilador harmônico)
- Visualização animada em 3D da densidade |ψ(x,y)|^2
- Método split-step semi-implícito
- Animação a 60 FPS

Requisitos:
- numpy
- matplotlib

Uso:
- Ajuste parâmetros na seção 'PARÂMETROS'
- Escolha o potencial
- Execute: python simulador_quantico_3D_60fps.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation

# ==============================================================================
# PARÂMETROS DA SIMULAÇÃO
# ==============================================================================

HBAR = 1.0       # Constante de Planck reduzida
M = 1.0          # Massa da partícula

# Malha espacial (reduzida para performance)
NX = NY = 80
LX = LY = 10.0
DX = LX / NX
DY = LY / NY
X = np.linspace(0, LX, NX)
Y = np.linspace(0, LY, NY)
X_grid, Y_grid = np.meshgrid(X, Y)

# Parâmetros temporais
DT = 0.005       # Passo temporal
STEPS = 300      # Número de frames
FPS = 60
ANIMATION_SPEED = 1000 / FPS  # ms por frame (~16.67ms para 60 FPS)

# ==============================================================================
# POTENCIAIS
# ==============================================================================

def potential_barrier_2d(X, Y, V0=10.0, width=2.0, center=(5.0, 5.0)):
    V = np.zeros_like(X)
    cx, cy = center
    mask = (np.abs(X-cx) < width/2) & (np.abs(Y-cy) < width/2)
    V[mask] = V0
    return V

def potential_well_2d(X, Y, V0=10.0, width=2.0, center=(5.0, 5.0)):
    V = np.ones_like(X) * V0
    cx, cy = center
    mask = (np.abs(X-cx) < width/2) & (np.abs(Y-cy) < width/2)
    V[mask] = 0
    return V

def potential_harmonic_oscillator_2d(X, Y, K=0.5, center=(5.0,5.0)):
    cx, cy = center
    return 0.5*K*((X-cx)**2 + (Y-cy)**2)

# Escolha do potencial
V = potential_barrier_2d(X_grid, Y_grid)
# V = potential_well_2d(X_grid, Y_grid)
# V = potential_harmonic_oscillator_2d(X_grid, Y_grid)

# ==============================================================================
# FUNÇÃO DE ONDA INICIAL
# ==============================================================================

def gaussian_wavepacket_2d(X, Y, x0=2.5, y0=5.0, sigma=0.5, kx0=10.0, ky0=0.0):
    psi = np.exp(-((X-x0)**2 + (Y-y0)**2)/(2*sigma**2)) * np.exp(1j*(kx0*X + ky0*Y))
    norm = np.sqrt(np.sum(np.abs(psi)**2) * DX * DY)
    return psi / norm

psi = gaussian_wavepacket_2d(X_grid, Y_grid)

# ==============================================================================
# MÉTODO DE EVOLUÇÃO (SPLIT-STEP)
# ==============================================================================

def evolve_psi(psi, V, dt, hbar, dx, dy):
    """Evolução semi-implícita: potencial no espaço real, cinética no espaço de Fourier"""
    # Operador de potencial (metade do passo)
    psi *= np.exp(-1j * V * dt / (2 * hbar))
    
    # Operador cinético no espaço de Fourier
    psi_k = np.fft.fft2(psi)
    kx = 2*np.pi*np.fft.fftfreq(NX, d=dx)
    ky = 2*np.pi*np.fft.fftfreq(NY, d=dy)
    KX, KY = np.meshgrid(kx, ky)
    psi_k *= np.exp(-1j * hbar*(KX**2 + KY**2)/(2*M) * dt)
    
    # Voltar ao espaço real
    psi = np.fft.ifft2(psi_k)
    
    # Operador de potencial novamente (metade do passo)
    psi *= np.exp(-1j * V * dt / (2 * hbar))
    
    # Normalização
    norm = np.sqrt(np.sum(np.abs(psi)**2)*dx*dy)
    return psi / norm

# ==============================================================================
# ANIMAÇÃO 3D
# ==============================================================================

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

def update(frame):
    global psi
    psi = evolve_psi(psi, V, DT, HBAR, DX, DY)
    ax.clear()
    prob = np.abs(psi)**2
    ax.plot_surface(X_grid, Y_grid, prob, cmap=cm.viridis, rstride=1, cstride=1, linewidth=0, antialiased=True)
    ax.set_zlim(0, np.max(prob)*1.1)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("|ψ|^2")
    ax.set_title(f"Evolução da função de onda 2D - Frame {frame}")
    return []

ani = FuncAnimation(fig, update, frames=STEPS, interval=ANIMATION_SPEED, blit=False)
plt.show()
