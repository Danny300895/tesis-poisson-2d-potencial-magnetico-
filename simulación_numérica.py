# -*- coding: utf-8 -*-
"""
@author: Danny Chicaiza
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, kron, eye, csc_matrix
from scipy.sparse.linalg import spsolve
from mpl_toolkits.mplot3d import Axes3D

# =================================================================
# 1. CONFIGURACIÓN GLOBAL DE ESTILO ACADÉMICO
# =================================================================
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'figure.dpi': 150
})

print("="*70)
print("CAPÍTULO 4: SIMULACIONES NUMÉRICAS")
print("Ecuación de Poisson 2D - Esquemas de 5 Puntos y NSFD")
print("="*70)

# =================================================================
#  CONFIGURACIÓN DE PARÁMETROS Y FUNCIONES BASE
# =================================================================
Lx = 1.0            # Longitud del dominio en x [m]
Ly = 1.0            # Longitud del dominio en y [m]

# -------------------------------
# Solución analítica y función fuente
# -------------------------------
def solucion_exacta(x, y):
    """Solución analítica de referencia (Whalen, 2025)."""
    return np.sin(np.pi * x) * np.sin(np.pi * y)

def funcion_fuente(x, y):
    """Término fuente f(x,y) para la ecuación de Poisson -Δu = f."""
    return 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)

# =================================================================
# 2. PROBLEMA DE PRUEBA (según Whalen, 2025)
# =================================================================
def solucion_exacta(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y)

def funcion_fuente(x, y):
    return 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)

# =================================================================
# 3. ESQUEMAS NUMÉRICOS
# =================================================================
def esquema_5_puntos(Nx, Ny, Lx=1.0, Ly=1.0):
    delta_x = Lx / Nx
    delta_y = Ly / Ny
    
    x = np.linspace(0, Lx, Nx + 1)
    y = np.linspace(0, Ly, Ny + 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    F = funcion_fuente(X, Y)
    U_exact = solucion_exacta(X, Y)
    
    A_1d_x = diags([1, -2, 1], [-1, 0, 1], shape=(Nx - 1, Nx - 1)) / delta_x**2
    A_1d_y = diags([1, -2, 1], [-1, 0, 1], shape=(Ny - 1, Ny - 1)) / delta_y**2
    I_x = eye(Nx - 1)
    I_y = eye(Ny - 1)
    
    A_2d = kron(A_1d_x, I_y) + kron(I_x, A_1d_y)
    A_csc = csc_matrix(A_2d)
    
    F_int = F[1:Nx, 1:Ny].flatten()
    U_int = spsolve(A_csc, -F_int)
    
    U_num = np.zeros((Nx + 1, Ny + 1))
    U_num[1:Nx, 1:Ny] = U_int.reshape((Nx - 1, Ny - 1))
    
    error_Linf = np.max(np.abs(U_num - U_exact))
    
    return x, y, X, Y, U_num, U_exact, error_Linf

def esquema_NSFD(Nx, Ny, Lx=1.0, Ly=1.0):
    delta_x = Lx / Nx
    delta_y = Ly / Ny
    
    # Función denominadora NSFD: phi(h) = h + h^3/6 (al cuadrado para 2da derivada)
    phi_x = (delta_x + delta_x**3 / 6)**2
    phi_y = (delta_y + delta_y**3 / 6)**2
    
    x = np.linspace(0, Lx, Nx + 1)
    y = np.linspace(0, Ly, Ny + 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    F = funcion_fuente(X, Y)
    U_exact = solucion_exacta(X, Y)
    
    A_1d_x = diags([1, -2, 1], [-1, 0, 1], shape=(Nx - 1, Nx - 1)) / phi_x
    A_1d_y = diags([1, -2, 1], [-1, 0, 1], shape=(Ny - 1, Ny - 1)) / phi_y
    I_x = eye(Nx - 1)
    I_y = eye(Ny - 1)
    
    A_2d = kron(A_1d_x, I_y) + kron(I_x, A_1d_y)
    A_csc = csc_matrix(A_2d)
    
    F_int = F[1:Nx, 1:Ny].flatten()
    U_int = spsolve(A_csc, -F_int)
    
    U_num = np.zeros((Nx + 1, Ny + 1))
    U_num[1:Nx, 1:Ny] = U_int.reshape((Nx - 1, Ny - 1))
    
    error_Linf = np.max(np.abs(U_num - U_exact))
    
    return x, y, X, Y, U_num, U_exact, error_Linf

# =================================================================
# 4. ILUSTRACIÓN 4-1: Solución Teórica vs. Esquemas (corte en y=0.5)
# =================================================================
print("\n[1/8] Generando Ilustración 4-1...")

N_demo = 20
delta_x_demo = 1.0 / N_demo
delta_y_demo = 1.0 / N_demo

x_d, y_d, X_d, Y_d, U_5pt, U_exact_d, _ = esquema_5_puntos(N_demo, N_demo)
_, _, _, _, U_nsfd, _, _ = esquema_NSFD(N_demo, N_demo)

idx_y = N_demo // 2
x_line = x_d
u_exact_line = U_exact_d[idx_y, :]
u_5pt_line = U_5pt[idx_y, :]
u_nsfd_line = U_nsfd[idx_y, :]

fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(x_line, u_exact_line, 'r-', linewidth=2.5, label='Solución Analítica (Teórica)')
ax1.plot(x_line, u_5pt_line, 'b--', linewidth=2.0, label=f'Esquema 5 Puntos ($\\Delta x = \\Delta y = {delta_x_demo:.4f}$)')
ax1.plot(x_line, u_nsfd_line, 'g-.', linewidth=2.0, label=f'Esquema NSFD ($\\Delta x = \\Delta y = {delta_x_demo:.4f}$)')
ax1.set_xlabel('$x$', fontsize=13)
ax1.set_ylabel('$u(x, 0.5)$', fontsize=13)
ax1.set_title('Solución Teórica vs. Esquemas Numéricos (corte en $y=0.5$)', fontsize=14)
ax1.legend(loc='best')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig('Ilustracion_4_1_Solucion_Teorica_vs_Numerica.png', bbox_inches='tight')
plt.show()

# =================================================================
# 5. ILUSTRACIÓN 4-2: Superficies 3D
# =================================================================
print("\n[2/8] Generando Ilustración 4-2...")

N_surf = 30
delta_x_surf = 1.0 / N_surf
delta_y_surf = 1.0 / N_surf

x_s, y_s, X_s, Y_s, U_5pt_s, U_exact_s, _ = esquema_5_puntos(N_surf, N_surf)
_, _, _, _, U_nsfd_s, _, _ = esquema_NSFD(N_surf, N_surf)

fig6 = plt.figure(figsize=(16, 5))

ax6a = fig6.add_subplot(131, projection='3d')
ax6a.plot_surface(X_s, Y_s, U_exact_s, cmap='viridis', edgecolor='none', alpha=0.9)
ax6a.set_title('Solución Analítica Exacta', fontsize=13)
ax6a.set_xlabel('$x$'); ax6a.set_ylabel('$y$'); ax6a.set_zlabel('$u(x,y)$')

ax6b = fig6.add_subplot(132, projection='3d')
ax6b.plot_surface(X_s, Y_s, U_5pt_s, cmap='plasma', edgecolor='none', alpha=0.9)
ax6b.set_title(f'Esquema 5 Puntos ($\\Delta x = \\Delta y = {delta_x_surf:.4f}$)', fontsize=13)
ax6b.set_xlabel('$x$'); ax6b.set_ylabel('$y$'); ax6b.set_zlabel('$u(x,y)$')

ax6c = fig6.add_subplot(133, projection='3d')
ax6c.plot_surface(X_s, Y_s, U_nsfd_s, cmap='cividis', edgecolor='none', alpha=0.9)
ax6c.set_title(f'Esquema NSFD ($\\Delta x = \\Delta y = {delta_x_surf:.4f}$)', fontsize=13)
ax6c.set_xlabel('$x$'); ax6c.set_ylabel('$y$'); ax6c.set_zlabel('$u(x,y)$')

plt.tight_layout()
plt.savefig('Ilustracion_4_2_Superficies_3D.png', bbox_inches='tight')
plt.show()

# =================================================================
# 6. ILUSTRACIONES 4-3 y 4-4: Curvas de error puntual vs x (Figura 1 del artículo)
# =================================================================
print("\n[3/8] Generando Ilustraciones 4-3 y 4-4 (Curvas de error puntual)...")

# Mallas para el análisis de convergencia puntual
M_values = [32, 64, 128, 256, 512]
colors = ['b+', 'k*', 'r--', 'g-.', 'm:']
markers = ['+', '*', 'o', 's', 'D']

# Calcular errores puntuales para el esquema de 5 puntos
errors_5pt_curves = []
x_curves_list = []

for M in M_values:
    x_c, y_c, X_c, Y_c, U_5pt_c, U_exact_c, _ = esquema_5_puntos(M, M)
    idx_y_c = M // 2
    x_curve = x_c
    error_curve = np.abs(U_exact_c[idx_y_c, :] - U_5pt_c[idx_y_c, :])
    errors_5pt_curves.append(error_curve)
    x_curves_list.append(x_curve)

# Calcular errores puntuales para el esquema NSFD
errors_nsfd_curves = []

for M in M_values:
    _, _, _, _, U_nsfd_c, U_exact_c, _ = esquema_NSFD(M, M)
    idx_y_c = M // 2
    error_curve = np.abs(U_exact_c[idx_y_c, :] - U_nsfd_c[idx_y_c, :])
    errors_nsfd_curves.append(error_curve)

# Encontrar el máximo error para fijar la escala vertical común
max_error_5pt = max(np.max(e) for e in errors_5pt_curves)
max_error_nsfd = max(np.max(e) for e in errors_nsfd_curves)
y_max = max(max_error_5pt, max_error_nsfd) * 1.1  # 10% de margen superior

# Ilustración 4-3: Esquema de 5 Puntos
fig_4_3, ax_4_3 = plt.subplots(figsize=(10, 6))
for i, M in enumerate(M_values):
    ax_4_3.plot(x_curves_list[i], errors_5pt_curves[i], markers[i], 
                markersize=6, linewidth=1.5, label=f'$M={M}$ ($\\Delta x = 1/{M}$)')

ax_4_3.set_xlabel('$x$', fontsize=13)
ax_4_3.set_ylabel('$|u(x, 0.5) - u_h(x, 0.5)|$', fontsize=13)
ax_4_3.set_title('Curvas del error absoluto para el esquema de cinco puntos (corte en $y=0.5$)', fontsize=14)
ax_4_3.legend(loc='best', fontsize=11)
ax_4_3.grid(True, linestyle='--', alpha=0.6)
ax_4_3.set_xlim(0, 1)
ax_4_3.set_ylim(0, y_max)
plt.tight_layout()
plt.savefig('Ilustracion_4_3_Error_Puntual_5Puntos.png', bbox_inches='tight')
plt.show()

# Ilustración 4-4: Esquema NSFD
fig_4_4, ax_4_4 = plt.subplots(figsize=(10, 6))
for i, M in enumerate(M_values):
    ax_4_4.plot(x_curves_list[i], errors_nsfd_curves[i], markers[i], 
                markersize=6, linewidth=1.5, label=f'$M={M}$ ($\\Delta x = 1/{M}$)')

ax_4_4.set_xlabel('$x$', fontsize=13)
ax_4_4.set_ylabel('$|u(x, 0.5) - u_h(x, 0.5)|$', fontsize=13)
ax_4_4.set_title('Curvas del error absoluto para el esquema NSFD (corte en $y=0.5$)', fontsize=14)
ax_4_4.legend(loc='best', fontsize=11)
ax_4_4.grid(True, linestyle='--', alpha=0.6)
ax_4_4.set_xlim(0, 1)
ax_4_4.set_ylim(0, y_max)  # MISMA ESCALA VERTICAL que Ilustración 4-3
plt.tight_layout()
plt.savefig('Ilustracion_4_4_Error_Puntual_NSFD.png', bbox_inches='tight')
plt.show()

# =================================================================
# 7. TABLA 4-1 Y ILUSTRACIONES 4-5, 4-6: Errores con mallas cuadradas
# =================================================================
print("\n[4/8] Calculando errores para diferentes refinamientos de malla...")

N_values = [32, 64, 128, 256, 512]
delta_x_values = []
errors_5pt = []
errors_nsfd = []

print(f"\n{'M':<5} | {'Δx = Δy':<12} | {'Error 5 Puntos':<15} | {'Orden':<6} | {'Error NSFD':<15} | {'Orden':<6}")
print("-" * 85)

for M in N_values:
    dx = 1.0 / M
    dy = 1.0 / M
    delta_x_values.append(dx)
    
    _, _, _, _, _, _, err_5pt = esquema_5_puntos(M, M)
    _, _, _, _, _, _, err_nsfd = esquema_NSFD(M, M)
    
    errors_5pt.append(err_5pt)
    errors_nsfd.append(err_nsfd)

for i, M in enumerate(N_values):
    if i == 0:
        print(f"{M:<5} | {delta_x_values[i]:<12.5f} | {errors_5pt[i]:<15.4e} | {'—':<6} | {errors_nsfd[i]:<15.4e} | {'—':<6}")
    else:
        ord_5 = np.log(errors_5pt[i-1] / errors_5pt[i]) / np.log(2)
        ord_N = np.log(errors_nsfd[i-1] / errors_nsfd[i]) / np.log(2)
        print(f"{M:<5} | {delta_x_values[i]:<12.5f} | {errors_5pt[i]:<15.4e} | {ord_5:<6.2f} | {errors_nsfd[i]:<15.4e} | {ord_N:<6.2f}")

dx_arr = np.array(delta_x_values)
err_5pt_arr = np.array(errors_5pt)
err_nsfd_arr = np.array(errors_nsfd)

# Ilustración 4-5: Escala Log-Log (SOLO referencia O(Δx²))
fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.loglog(dx_arr, err_5pt_arr, 'bo-', linewidth=2, markersize=8, label='Error 5 Puntos ($L^\\infty$)')
ax2.loglog(dx_arr, err_nsfd_arr, 'rs-', linewidth=2, markersize=8, label='Error NSFD ($L^\\infty$)')

ref_dx2 = err_5pt_arr[0] * (dx_arr / dx_arr[0])**2
ax2.loglog(dx_arr, ref_dx2, 'k--', linewidth=1.5, label='Referencia $\\mathcal{O}(\\Delta x^2)$')

ax2.set_xlabel('Paso de discretización $\\Delta x = \\Delta y$', fontsize=13)
ax2.set_ylabel('Error en norma $L^\\infty$', fontsize=13)
ax2.set_title('Error vs. Paso de Discretización (escala log-log)', fontsize=14)
ax2.legend(loc='best')
ax2.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig('Ilustracion_4_5_Error_vs_DeltaX_LogLog.png', bbox_inches='tight')
plt.show()

# Ilustración 4-6: Escala Lineal (La "parábola que se aplana")
fig3, ax3 = plt.subplots(figsize=(10, 6))
ax3.plot(dx_arr, err_5pt_arr, 'bo-', linewidth=2, markersize=8, label='5 Puntos')
ax3.plot(dx_arr, err_nsfd_arr, 'rs-', linewidth=2, markersize=8, label='NSFD')
ax3.axhline(y=0, color='k', linestyle='-', linewidth=0.8)

ax3.set_xlabel('Paso de discretización $\\Delta x = \\Delta y$', fontsize=13)
ax3.set_ylabel('Error en norma $L^\\infty$', fontsize=13)
ax3.set_title('Convergencia: Error vs. $\\Delta x$ (escala lineal)', fontsize=14)
ax3.legend(loc='best')
ax3.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('Ilustracion_4_6_Convergencia_Lineal.png', bbox_inches='tight')
plt.show()

# =================================================================
# 8. TABLAS 4-2, 4-3 Y ILUSTRACIONES 4-7, 4-8 (Estudios direccionales)
# =================================================================
print("\n[5/8] Estudios de convergencia separados...")

# 8.1 Error vs. Δx con Δy fijo
N_y_fijo = 128
delta_y_fijo = 1.0 / N_y_fijo
Nx_values = [8, 16, 32, 64, 128]
delta_x_dir_values = [1.0 / N for N in Nx_values]
errors_x_fijo_5pt = []
errors_x_fijo_nsfd = []

for Nx in Nx_values:
    _, _, _, _, _, _, err_5pt = esquema_5_puntos(Nx, N_y_fijo)
    _, _, _, _, _, _, err_nsfd = esquema_NSFD(Nx, N_y_fijo)
    errors_x_fijo_5pt.append(err_5pt)
    errors_x_fijo_nsfd.append(err_nsfd)

fig4, ax4 = plt.subplots(figsize=(10, 6))
ax4.loglog(delta_x_dir_values, errors_x_fijo_5pt, 'bo-', linewidth=2, markersize=8, label='5 Puntos')
ax4.loglog(delta_x_dir_values, errors_x_fijo_nsfd, 'rs-', linewidth=2, markersize=8, label='NSFD')
ref_dx2_dir = errors_x_fijo_5pt[0] * (np.array(delta_x_dir_values) / delta_x_dir_values[0])**2
ax4.loglog(delta_x_dir_values, ref_dx2_dir, 'k--', linewidth=1.5, label='Referencia $\\mathcal{O}(\\Delta x^2)$')
ax4.set_xlabel(f'Paso espacial $\\Delta x$ (con $\\Delta y = {delta_y_fijo:.5f}$ fijo)', fontsize=13)
ax4.set_ylabel('Error en norma $L^\\infty$', fontsize=13)
ax4.set_title('Error vs. $\\Delta x$ (con $\\Delta y$ fijo)', fontsize=14)
ax4.legend(loc='best')
ax4.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig('Ilustracion_4_7_Error_vs_DeltaX.png', bbox_inches='tight')
plt.show()

# 8.2 Error vs. Δy con Δx fijo
N_x_fijo = 128
delta_x_fijo = 1.0 / N_x_fijo
Ny_values = [8, 16, 32, 64, 128]
delta_y_dir_values = [1.0 / N for N in Ny_values]
errors_y_fijo_5pt = []
errors_y_fijo_nsfd = []

for Ny in Ny_values:
    _, _, _, _, _, _, err_5pt = esquema_5_puntos(N_x_fijo, Ny)
    _, _, _, _, _, _, err_nsfd = esquema_NSFD(N_x_fijo, Ny)
    errors_y_fijo_5pt.append(err_5pt)
    errors_y_fijo_nsfd.append(err_nsfd)

fig5, ax5 = plt.subplots(figsize=(10, 6))
ax5.loglog(delta_y_dir_values, errors_y_fijo_5pt, 'bo-', linewidth=2, markersize=8, label='5 Puntos')
ax5.loglog(delta_y_dir_values, errors_y_fijo_nsfd, 'rs-', linewidth=2, markersize=8, label='NSFD')
ref_dy2_dir = errors_y_fijo_5pt[0] * (np.array(delta_y_dir_values) / delta_y_dir_values[0])**2
ax5.loglog(delta_y_dir_values, ref_dy2_dir, 'k--', linewidth=1.5, label='Referencia $\\mathcal{O}(\\Delta y^2)$')
ax5.set_xlabel(f'Paso espacial $\\Delta y$ (con $\\Delta x = {delta_x_fijo:.5f}$ fijo)', fontsize=13)
ax5.set_ylabel('Error en norma $L^\\infty$', fontsize=13)
ax5.set_title('Error vs. $\\Delta y$ (con $\\Delta x$ fijo)', fontsize=14)
ax5.legend(loc='best')
ax5.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig('Ilustracion_4_8_Error_vs_DeltaY.png', bbox_inches='tight')
plt.show()