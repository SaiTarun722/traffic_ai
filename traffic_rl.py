# ============================================================
#  TrafficIQ – AI Traffic Signal Controller
#  Algorithm : Q-Learning (Reinforcement Learning)
#  Author    : Your Name | AIML Branch | 3rd Year
#  Use case  : Minimize vehicle wait time at 4-way intersection
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import random
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. TRAFFIC ENVIRONMENT
# ─────────────────────────────────────────────
class TrafficEnv:
    """
    4-way intersection environment.
    State  : (q_north, q_south, q_east, q_west) — queue lengths (0-8 each)
    Actions: 0 = NS_GREEN (North-South gets green)
             1 = EW_GREEN (East-West gets green)
    Reward : negative total queue length (agent minimizes waiting)
    """
    def __init__(self, max_queue=8, spawn_rate=0.2):
        self.max_queue  = max_queue
        self.spawn_rate = spawn_rate
        self.reset()

    def reset(self):
        self.queues = np.zeros(4, dtype=int)  # [N, S, E, W]
        self.phase  = 0  # 0=EW_GREEN, 1=NS_GREEN
        self.step_count = 0
        return self._get_state()

    def _get_state(self):
        # Discretize queues into 4 buckets each → 4^4 = 256 states
        buckets = np.minimum(self.queues // 2, 3)
        state = buckets[0]*64 + buckets[1]*16 + buckets[2]*4 + buckets[3]
        return int(state)

    def step(self, action):
        self.step_count += 1

        # Spawn new vehicles
        for i in range(4):
            if random.random() < self.spawn_rate:
                self.queues[i] = min(self.max_queue, self.queues[i] + 1)

        # Clear vehicles in green direction
        green_lanes = [0, 1] if action == 1 else [2, 3]  # NS or EW
        for lane in green_lanes:
            cleared = min(self.queues[lane], random.randint(1, 3))
            self.queues[lane] = max(0, self.queues[lane] - cleared)

        # Reward = negative total queue (less waiting = higher reward)
        reward = -int(np.sum(self.queues))

        # Episode ends after 100 steps
        done = self.step_count >= 100
        return self._get_state(), reward, done

    def get_avg_wait(self):
        return np.sum(self.queues) / 4.0


# ─────────────────────────────────────────────
# 2. Q-LEARNING AGENT
# ─────────────────────────────────────────────
class QLearningAgent:
    """
    Q-Learning: Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
    """
    def __init__(self, n_states=256, n_actions=2,
                 alpha=0.3, gamma=0.9,
                 epsilon=1.0, epsilon_decay=0.97, epsilon_min=0.05):

        self.n_states      = n_states
        self.n_actions     = n_actions
        self.alpha         = alpha    # learning rate
        self.gamma         = gamma    # discount factor
        self.epsilon       = epsilon  # exploration rate
        self.epsilon_decay = epsilon_decay
        self.epsilon_min   = epsilon_min

        # Q-table: rows=states, cols=actions
        self.q_table = np.zeros((n_states, n_actions))
        self.update_count = 0

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)  # explore
        return np.argmax(self.q_table[state])              # exploit

    def update(self, state, action, reward, next_state):
        best_next = np.max(self.q_table[next_state])
        td_target = reward + self.gamma * best_next
        td_error  = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error
        self.update_count += 1

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ─────────────────────────────────────────────
# 3. FIXED TIMER BASELINE
# ─────────────────────────────────────────────
class FixedTimerController:
    """Traditional fixed-cycle traffic light (30s each phase)."""
    def __init__(self, cycle=30):
        self.cycle = cycle
        self.step  = 0

    def choose_action(self, state=None):
        self.step += 1
        return 0 if (self.step // self.cycle) % 2 == 0 else 1


# ─────────────────────────────────────────────
# 4. TRAINING
# ─────────────────────────────────────────────
def train(episodes=300):
    env   = TrafficEnv()
    agent = QLearningAgent()

    episode_rewards  = []
    episode_waits    = []
    epsilon_history  = []

    print("="*55)
    print("  TrafficIQ — Q-Learning Training")
    print("="*55)
    print(f"{'Episode':>10} {'Avg Reward':>12} {'Avg Wait':>10} {'Epsilon':>10}")
    print("-"*55)

    for ep in range(1, episodes+1):
        state  = env.reset()
        total_reward = 0
        waits  = []

        while True:
            action              = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state)
            state        = next_state
            total_reward += reward
            waits.append(env.get_avg_wait())
            if done:
                break

        agent.decay_epsilon()
        avg_wait = np.mean(waits)
        episode_rewards.append(total_reward)
        episode_waits.append(avg_wait)
        epsilon_history.append(agent.epsilon)

        if ep % 30 == 0 or ep == 1:
            print(f"{ep:>10} {total_reward/100:>12.2f} {avg_wait:>10.2f}s {agent.epsilon:>10.4f}")

    print("="*55)
    print(f"✅ Training complete! Final avg wait: {episode_waits[-1]:.2f}s")
    return agent, episode_rewards, episode_waits, epsilon_history


# ─────────────────────────────────────────────
# 5. EVALUATE vs FIXED TIMER
# ─────────────────────────────────────────────
def evaluate(agent, n_episodes=50):
    env_ai    = TrafficEnv()
    env_fixed = TrafficEnv()
    fixed     = FixedTimerController()

    ai_waits, fixed_waits = [], []

    for _ in range(n_episodes):
        # AI agent
        s = env_ai.reset(); w = []
        while True:
            a = np.argmax(agent.q_table[s])  # pure exploit
            s, _, done = env_ai.step(a)
            w.append(env_ai.get_avg_wait())
            if done: break
        ai_waits.append(np.mean(w))

        # Fixed timer
        s = env_fixed.reset(); w = []
        fixed.step = 0
        while True:
            a = fixed.choose_action(s)
            s, _, done = env_fixed.step(a)
            w.append(env_fixed.get_avg_wait())
            if done: break
        fixed_waits.append(np.mean(w))

    ai_avg    = np.mean(ai_waits)
    fixed_avg = np.mean(fixed_waits)
    improve   = (fixed_avg - ai_avg) / fixed_avg * 100

    print(f"\n{'─'*45}")
    print(f"  Fixed Timer Avg Wait : {fixed_avg:.2f}s")
    print(f"  AI Agent  Avg Wait   : {ai_avg:.2f}s")
    print(f"  Improvement          : {improve:.1f}% faster 🎉")
    print(f"{'─'*45}")
    return ai_avg, fixed_avg, improve


# ─────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────
def plot_results(episode_waits, epsilon_history, ai_avg, fixed_avg, improve):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("TrafficIQ — Q-Learning Results", fontsize=16, fontweight='bold', color='#1a1a2e')

    # ── Learning Curve ──
    ax = axes[0,0]
    smoothed = pd.Series(episode_waits).rolling(15, min_periods=1).mean()
    ax.plot(episode_waits, alpha=0.3, color='#3b82f6', linewidth=1)
    ax.plot(smoothed, color='#10b981', linewidth=2.5, label='AI Agent (smoothed)')
    ax.axhline(fixed_avg, color='#ef4444', linewidth=1.5, linestyle='--', label=f'Fixed Timer ({fixed_avg:.1f}s)')
    ax.set_title("Learning Curve — Avg Wait per Episode")
    ax.set_xlabel("Episode"); ax.set_ylabel("Avg Wait (s)")
    ax.legend(); ax.grid(alpha=0.3)

    # ── Epsilon Decay ──
    ax = axes[0,1]
    ax.plot(epsilon_history, color='#f59e0b', linewidth=2)
    ax.fill_between(range(len(epsilon_history)), epsilon_history, alpha=0.15, color='#f59e0b')
    ax.set_title("Exploration Rate (ε) Decay")
    ax.set_xlabel("Episode"); ax.set_ylabel("Epsilon")
    ax.grid(alpha=0.3)
    ax.annotate("Exploring randomly", xy=(0, 1.0), xytext=(10, 0.9),
                fontsize=9, color='#f59e0b')
    ax.annotate("Mostly exploiting", xy=(len(epsilon_history)-1, epsilon_history[-1]),
                xytext=(len(epsilon_history)*0.6, 0.3), fontsize=9, color='#10b981')

    # ── Comparison Bar ──
    ax = axes[1,0]
    bars = ax.bar(['Fixed Timer', 'AI Agent (Q-Learning)'],
                  [fixed_avg, ai_avg],
                  color=['#ef4444','#10b981'], edgecolor='white', width=0.5)
    ax.set_title("Average Vehicle Wait Time")
    ax.set_ylabel("Seconds")
    for bar, v in zip(bars, [fixed_avg, ai_avg]):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.3, f'{v:.1f}s', ha='center', fontweight='bold')
    ax.set_ylim(0, fixed_avg*1.3)
    ax.grid(axis='y', alpha=0.3)

    # ── Improvement Summary ──
    ax = axes[1,1]
    ax.axis('off')
    summary = f"""
    📊 PROJECT SUMMARY
    ─────────────────────────────
    Algorithm     :  Q-Learning
    State Space   :  256 states
    Actions       :  2 (NS/EW green)
    Episodes      :  300
    Learning Rate :  α = 0.3
    Discount      :  γ = 0.9
    ─────────────────────────────
    Fixed Timer   :  {fixed_avg:.1f}s avg wait
    AI Agent      :  {ai_avg:.1f}s avg wait
    Improvement   :  {improve:.1f}% reduction ✅
    ─────────────────────────────
    Real Impact   :  In a city with 1000
    intersections, this saves
    ~{improve:.0f}% fuel & emissions!
    """
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f9ff', alpha=0.8))

    plt.tight_layout()
    plt.savefig("traffic_rl_results.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("\n📊 Results saved → traffic_rl_results.png")


# ─────────────────────────────────────────────
# 7. Q-TABLE HEATMAP
# ─────────────────────────────────────────────
def plot_qtable(agent):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Q-Table Visualization (first 50 states)", fontsize=13, fontweight='bold')

    titles = ['Action 0: EW_GREEN', 'Action 1: NS_GREEN']
    for i, ax in enumerate(axes):
        data = agent.q_table[:50, i].reshape(10, 5)
        im = ax.imshow(data, cmap='RdYlGn', aspect='auto')
        ax.set_title(titles[i])
        ax.set_xlabel("State bucket (col)"); ax.set_ylabel("State bucket (row)")
        plt.colorbar(im, ax=ax, label='Q-value')

    plt.tight_layout()
    plt.savefig("qtable_heatmap.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("📊 Q-table saved → qtable_heatmap.png")


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Train
    agent, ep_rewards, ep_waits, eps_hist = train(episodes=300)

    # Evaluate
    ai_avg, fixed_avg, improve = evaluate(agent, n_episodes=50)

    # Plot
    plot_results(ep_waits, eps_hist, ai_avg, fixed_avg, improve)
    plot_qtable(agent)

    print("\n✅ All done!")
    print("Files generated:")
    print("  → traffic_rl_results.png")
    print("  → qtable_heatmap.png")
    print("\nOpen traffic_ai_demo.html in browser for live simulation!")
