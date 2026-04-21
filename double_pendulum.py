"""
Double Pendulum Simulator with Visualization
Demonstrates chaotic dynamics and solves the coupled differential equations
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import odeint
import matplotlib.patches as patches
from matplotlib.lines import Line2D

class DoublePendulum:
    """
    A class to simulate and visualize a double pendulum system.
    
    The double pendulum is governed by coupled nonlinear differential equations
    derived from Lagrangian mechanics.
    """
    
    def __init__(self, m1=1.0, m2=1.0, l1=1.0, l2=1.0, g=9.81):
        """
        Initialize the double pendulum.
        
        Parameters:
        -----------
        m1, m2 : float
            Masses of the first and second pendulum bobs (kg)
        l1, l2 : float
            Lengths of the first and second pendulum rods (m)
        g : float
            Gravitational acceleration (m/s^2)
        """
        self.m1 = m1
        self.m2 = m2
        self.l1 = l1
        self.l2 = l2
        self.g = g
    
    def derivatives(self, state, t):
        """
        Calculate the derivatives for the double pendulum system.
        
        This implements the coupled nonlinear ODEs derived from Lagrangian mechanics:
        
        d²θ₁/dt² = [-g(2m₁+m₂)sin(θ₁) - m₂g·sin(θ₁-2θ₂) - 2sin(θ₁-θ₂)m₂(l₂θ̇₂² + l₁θ̇₁²cos(θ₁-θ₂))] 
                   / [l₁(2m₁ + m₂ - m₂cos(2θ₁-2θ₂))]
        
        d²θ₂/dt² = [2sin(θ₁-θ₂)(l₁θ̇₁²(m₁+m₂) + g(m₁+m₂)cos(θ₁) + l₂θ̇₂²m₂cos(θ₁-θ₂))]
                   / [l₂(2m₁ + m₂ - m₂cos(2θ₁-2θ₂))]
        
        Parameters:
        -----------
        state : array-like
            [θ₁, θ̇₁, θ₂, θ̇₂] - angles and angular velocities
        t : float
            Time (not used in autonomous system, but required by odeint)
        
        Returns:
        --------
        dstate : array
            [θ̇₁, θ̈₁, θ̇₂, θ̈₂] - derivatives of state variables
        """
        theta1, theta1_dot, theta2, theta2_dot = state
        
        # Helper variable: difference angle
        delta = theta1 - theta2
        sin_delta = np.sin(delta)
        cos_delta = np.cos(delta)
        sin_theta1 = np.sin(theta1)
        sin_theta2 = np.sin(theta2)
        cos_theta1 = np.cos(theta1)
        
        # Denominator (appears in both equations)
        denominator = self.l1 * (2*self.m1 + self.m2 - self.m2*np.cos(2*delta))
        
        # Numerator for θ̈₁
        num1 = (-self.g * (2*self.m1 + self.m2) * sin_theta1
                - self.m2 * self.g * np.sin(theta1 - 2*theta2)
                - 2 * sin_delta * self.m2 * 
                  (self.l2 * theta2_dot**2 + self.l1 * theta1_dot**2 * cos_delta))
        
        theta1_double_dot = num1 / denominator
        
        # Numerator for θ̈₂
        num2 = (2 * sin_delta * 
                (self.l1 * theta1_dot**2 * (self.m1 + self.m2) +
                 self.g * (self.m1 + self.m2) * cos_theta1 +
                 self.l2 * theta2_dot**2 * self.m2 * cos_delta))
        
        theta2_double_dot = num2 / (self.l2 * denominator)
        
        return [theta1_dot, theta1_double_dot, theta2_dot, theta2_double_dot]
    
    def get_positions(self, state):
        """
        Convert angles to Cartesian positions.
        
        Parameters:
        -----------
        state : array-like or 2D array
            If 1D: single state [θ₁, θ̇₁, θ₂, θ̇₂]
            If 2D: multiple states (for trajectory)
        
        Returns:
        --------
        x1, y1, x2, y2 : arrays
            Cartesian coordinates of the two masses
        """
        if state.ndim == 1:
            state = state.reshape(1, -1)
        
        theta1 = state[:, 0]
        theta2 = state[:, 2]
        
        # Position of first mass
        x1 = self.l1 * np.sin(theta1)
        y1 = -self.l1 * np.cos(theta1)
        
        # Position of second mass
        x2 = x1 + self.l2 * np.sin(theta2)
        y2 = y1 - self.l2 * np.cos(theta2)
        
        return x1, y1, x2, y2
    
    def solve(self, theta1_0, theta2_0, theta1_dot_0=0, theta2_dot_0=0, 
              t_max=20, dt=0.01):
        """
        Solve the differential equations numerically.
        
        Parameters:
        -----------
        theta1_0, theta2_0 : float
            Initial angles (radians)
        theta1_dot_0, theta2_dot_0 : float
            Initial angular velocities (rad/s)
        t_max : float
            Maximum simulation time (seconds)
        dt : float
            Time step for integration
        
        Returns:
        --------
        t : array
            Time array
        solution : array
            Solution array with shape (len(t), 4)
        """
        initial_state = [theta1_0, theta1_dot_0, theta2_0, theta2_dot_0]
        t = np.arange(0, t_max, dt)
        
        # Use scipy's odeint for robust numerical integration
        solution = odeint(self.derivatives, initial_state, t)
        
        return t, solution


def plot_system_explanation():
    """
    Create a figure explaining the double pendulum system and its equations.
    """
    fig = plt.figure(figsize=(14, 10))
    
    # Title
    fig.suptitle('Double Pendulum: System and Equations of Motion', 
                 fontsize=16, fontweight='bold')
    
    # Subplot 1: System diagram
    ax1 = plt.subplot(2, 2, 1)
    ax1.set_xlim(-0.2, 1.5)
    ax1.set_ylim(-2.2, 0.3)
    ax1.set_aspect('equal')
    ax1.axis('off')
    ax1.set_title('System Geometry', fontweight='bold')
    
    # Draw the system at some angle
    theta1_ex, theta2_ex = np.pi/4, np.pi/3
    x1 = np.sin(theta1_ex)
    y1 = -np.cos(theta1_ex)
    x2 = x1 + np.sin(theta2_ex)
    y2 = y1 - np.cos(theta2_ex)
    
    # Pivot point
    ax1.plot(0, 0, 'ko', markersize=10, label='Pivot')
    
    # First rod
    ax1.plot([0, x1], [0, y1], 'b-', linewidth=2)
    ax1.plot(x1, y1, 'ro', markersize=12, label=f'Mass m₁')
    
    # Second rod
    ax1.plot([x1, x2], [y1, y2], 'g-', linewidth=2)
    ax1.plot(x2, y2, 'mo', markersize=12, label=f'Mass m₂')
    
    # Angles
    angle1_arc = np.linspace(-np.pi/2, -np.pi/2 + theta1_ex, 30)
    ax1.plot(0.3*np.sin(angle1_arc), -0.3*np.cos(angle1_arc), 'r--', linewidth=1.5)
    ax1.text(0.2, -0.15, 'θ₁', fontsize=12, color='red', fontweight='bold')
    
    angle2_arc = np.linspace(-np.pi/2 + theta1_ex, -np.pi/2 + theta1_ex + theta2_ex, 20)
    ax1.plot(x1 + 0.25*np.sin(angle2_arc), y1 - 0.25*np.cos(angle2_arc), 'g--', linewidth=1.5)
    ax1.text(x1+0.15, y1-0.25, 'θ₂', fontsize=12, color='green', fontweight='bold')
    
    # Length labels
    ax1.text(x1/2-0.1, y1/2, 'l₁', fontsize=11, fontweight='bold')
    ax1.text((x1+x2)/2, (y1+y2)/2, 'l₂', fontsize=11, fontweight='bold')
    
    ax1.legend(loc='upper right', fontsize=9)
    
    # Subplot 2: Lagrangian derivation
    ax2 = plt.subplot(2, 2, 2)
    ax2.axis('off')
    ax2.set_title('Lagrangian Mechanics Approach', fontweight='bold')
    
    derivation_text = r'''
$\textbf{Position of Masses:}$
$x_1 = l_1 \sin\theta_1, \quad y_1 = -l_1 \cos\theta_1$
$x_2 = l_1 \sin\theta_1 + l_2 \sin\theta_2$
$y_2 = -l_1 \cos\theta_1 - l_2 \cos\theta_2$

$\textbf{Kinetic Energy:}$
$T = \frac{1}{2}m_1 l_1^2 \dot{\theta}_1^2 + \frac{1}{2}m_2(l_1^2\dot{\theta}_1^2 + l_2^2\dot{\theta}_2^2$
$\quad + 2l_1 l_2 \dot{\theta}_1\dot{\theta}_2\cos(\theta_1-\theta_2))$

$\textbf{Potential Energy:}$
$V = -m_1 g l_1 \cos\theta_1 - m_2 g(l_1\cos\theta_1 + l_2\cos\theta_2)$

$\textbf{Lagrangian:}$
$L = T - V$

$\textbf{Euler-Lagrange Equations:}$
$\frac{d}{dt}\frac{\partial L}{\partial\dot{\theta}_i} - \frac{\partial L}{\partial\theta_i} = 0$
    '''
    
    ax2.text(0.05, 0.95, derivation_text, transform=ax2.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Subplot 3: Equations of motion
    ax3 = plt.subplot(2, 2, 3)
    ax3.axis('off')
    ax3.set_title('Equations of Motion (Coupled Nonlinear ODEs)', fontweight='bold')
    
    equations_text = r'''
$\ddot{\theta}_1 = \frac{-g(2m_1+m_2)\sin\theta_1 - m_2 g\sin(\theta_1-2\theta_2) 
  - 2\sin(\theta_1-\theta_2)m_2(l_2\dot{\theta}_2^2 + l_1\dot{\theta}_1^2\cos(\theta_1-\theta_2))}{l_1(2m_1+m_2-m_2\cos(2(\theta_1-\theta_2)))}$

$\ddot{\theta}_2 = \frac{2\sin(\theta_1-\theta_2)[l_1\dot{\theta}_1^2(m_1+m_2) + g(m_1+m_2)\cos\theta_1 + l_2\dot{\theta}_2^2 m_2\cos(\theta_1-\theta_2)]}{l_2(2m_1+m_2-m_2\cos(2(\theta_1-\theta_2)))}$

$\textbf{Key Features:}$
$\bullet$ Nonlinear terms: $\sin\theta_1, \sin\theta_2, \sin(\theta_1-\theta_2)$
$\bullet$ Coupled angular velocities: $\dot{\theta}_1\dot{\theta}_2$ terms
$\bullet$ These lead to chaotic behavior for large initial angles
$\bullet$ Numerical integration required (no closed-form solution)
    '''
    
    ax3.text(0.05, 0.95, equations_text, transform=ax3.transAxes,
            fontsize=9.5, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    # Subplot 4: Numerical solution method
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    ax4.set_title('Numerical Solution Method', fontweight='bold')
    
    method_text = '''
METHOD: Runge-Kutta 4th Order (via scipy.integrate.odeint)

ADVANTAGES:
• Handles stiff and non-stiff equations
• 4th order accuracy
• Adaptive step sizes
• Well-tested and reliable

INITIAL CONDITIONS:
• θ₁(0), θ₂(0): initial angles [radians]
• dθ₁/dt(0), dθ₂/dt(0): initial angular velocities [rad/s]

STATE VECTOR:
y = [θ₁, dθ₁/dt, θ₂, dθ₂/dt]

CHAOTIC REGION:
• Small perturbations → large divergence
• Sensitive to initial conditions
• System behavior unpredictable long-term
    '''
    
    ax4.text(0.05, 0.95, method_text, transform=ax4.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
    
    plt.tight_layout()
    return fig


def animate_double_pendulum(t, solution, pendulum, filename='double_pendulum.mp4'):
    """
    Create an animation of the double pendulum motion.
    
    Parameters:
    -----------
    t : array
        Time array
    solution : array
        Solution array from solve()
    pendulum : DoublePendulum
        The pendulum system
    filename : str
        Output filename for the animation
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left plot: Pendulum animation
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-2.5, 0.5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('x (m)', fontsize=10)
    ax1.set_ylabel('y (m)', fontsize=10)
    ax1.set_title('Double Pendulum Animation', fontweight='bold', fontsize=12)
    
    # Trajectory plot
    x1_all, y1_all, x2_all, y2_all = pendulum.get_positions(solution)
    
    # Line objects
    rod1, = ax1.plot([], [], 'b-', linewidth=2, label='Rod 1')
    rod2, = ax1.plot([], [], 'g-', linewidth=2, label='Rod 2')
    mass1, = ax1.plot([], [], 'ro', markersize=12, label='m₁')
    mass2, = ax1.plot([], [], 'mo', markersize=12, label='m₂')
    pivot, = ax1.plot([0], [0], 'k*', markersize=15, label='Pivot')
    
    # Trajectory line for second mass (shows chaos)
    trajectory, = ax1.plot([], [], 'c-', alpha=0.3, linewidth=0.5)
    
    ax1.legend(loc='upper right', fontsize=9)
    time_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes, fontsize=10)
    energy_text = ax1.text(0.02, 0.90, '', transform=ax1.transAxes, fontsize=9)
    
    # Right plot: Energy and angles
    ax2.set_xlabel('Time (s)', fontsize=10)
    ax2.set_ylabel('Angle (rad)', fontsize=10)
    ax2.set_title('Angles vs Time', fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    line_theta1, = ax2.plot([], [], 'r-', label='θ₁', linewidth=1.5)
    line_theta2, = ax2.plot([], [], 'g-', label='θ₂', linewidth=1.5)
    point_theta1, = ax2.plot([], [], 'ro', markersize=6)
    point_theta2, = ax2.plot([], [], 'go', markersize=6)
    
    ax2.legend(loc='upper right', fontsize=9)
    ax2.set_xlim(0, t[-1])
    
    # Calculate energy for reference
    def calculate_energy(state):
        theta1, theta1_dot, theta2, theta2_dot = state
        # Kinetic energy
        KE = (0.5 * pendulum.m1 * (pendulum.l1 * theta1_dot)**2 +
              0.5 * pendulum.m2 * ((pendulum.l1*theta1_dot)**2 + (pendulum.l2*theta2_dot)**2 +
              2*pendulum.l1*pendulum.l2*theta1_dot*theta2_dot*np.cos(theta1-theta2)))
        
        # Potential energy (taking zero at pivot)
        PE = (-pendulum.m1 * pendulum.g * pendulum.l1 * np.cos(theta1) -
              pendulum.m2 * pendulum.g * (pendulum.l1*np.cos(theta1) + pendulum.l2*np.cos(theta2)))
        
        return KE + PE
    
    E0 = calculate_energy(solution[0])
    
    def animate(frame):
        if frame >= len(t):
            return
        
        x1, y1, x2, y2 = pendulum.get_positions(solution[frame])
        
        # Update rods and masses
        rod1.set_data([0, x1[0]], [0, y1[0]])
        rod2.set_data([x1[0], x2[0]], [y1[0], y2[0]])
        mass1.set_data([x1[0]], [y1[0]])
        mass2.set_data([x2[0]], [y2[0]])
        
        # Update trajectory (last 500 frames)
        start_idx = max(0, frame - 500)
        trajectory.set_data(x2_all[start_idx:frame], y2_all[start_idx:frame])
        
        # Update text
        time_text.set_text(f'Time: {t[frame]:.2f} s')
        E_current = calculate_energy(solution[frame])
        energy_error = 100 * abs(E_current - E0) / abs(E0)
        energy_text.set_text(f'Energy error: {energy_error:.2f}%')
        
        # Update angle plot
        line_theta1.set_data(t[:frame], solution[:frame, 0])
        line_theta2.set_data(t[:frame], solution[:frame, 2])
        point_theta1.set_data([t[frame]], [solution[frame, 0]])
        point_theta2.set_data([t[frame]], [solution[frame, 2]])
        
        # Auto-scale y-axis for angles
        if frame > 0:
            y_min = min(np.min(solution[:frame, 0]), np.min(solution[:frame, 2]))
            y_max = max(np.max(solution[:frame, 0]), np.max(solution[:frame, 2]))
            ax2.set_ylim(y_min - 0.2, y_max + 0.2)
        
        return rod1, rod2, mass1, mass2, pivot, trajectory, line_theta1, line_theta2, \
               point_theta1, point_theta2, time_text, energy_text
    
    anim = FuncAnimation(fig, animate, frames=len(t), interval=50,
                        blit=True, repeat=True)
    
    plt.tight_layout()
    return fig, anim


# Main execution
if __name__ == "__main__":
    print("=" * 70)
    print("DOUBLE PENDULUM SIMULATOR")
    print("=" * 70)
    
    # Create explanation figure
    print("\n[1/3] Creating system explanation and derivation...")
    fig_explanation = plot_system_explanation()
    plt.savefig('double_pendulum_explanation.png', dpi=150, bbox_inches='tight')
    print("      Saved: double_pendulum_explanation.png")
    
    # Initialize pendulum with equal masses and lengths
    print("\n[2/3] Solving differential equations...")
    pendulum = DoublePendulum(m1=1.0, m2=1.0, l1=1.0, l2=1.0, g=9.81)
    
    # Initial conditions: both angles 90 degrees, at rest
    theta1_0 = np.pi / 2    # 90 degrees
    theta2_0 = np.pi / 2    # 90 degrees
    
    t, solution = pendulum.solve(theta1_0, theta2_0, t_max=20, dt=0.01)
    print(f"      Solved {len(t)} timesteps over {t[-1]:.1f} seconds")
    
    # Create animation
    print("\n[3/3] Creating animation...")
    fig_animation, anim = animate_double_pendulum(t, solution, pendulum)
    
    # Optionally save animation (requires ffmpeg)
    try:
        print("      Saving animation (this may take a moment)...")
        anim.save('double_pendulum_animation.mp4', writer='ffmpeg', fps=30)
        print("      Saved: double_pendulum_animation.mp4")
    except Exception as e:
        print(f"      Animation save skipped: {e}")
        print("      (Install ffmpeg for video output)")
    
    print("\n" + "=" * 70)
    print("SIMULATION COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  • double_pendulum_explanation.png - System description and equations")
    print("  • double_pendulum_animation.mp4   - System animation (if ffmpeg available)")
    print("\nFiles will be saved in the current directory.")
    
    plt.show()