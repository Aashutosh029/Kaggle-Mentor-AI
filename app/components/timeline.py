import streamlit as st
import time
from datetime import datetime

class AgentTimeline:
    """
    Renders an Execution Timeline for the agents using Streamlit status components,
    tracking start times, end times, and execution durations.
    """
    def __init__(self):
        st.write("### ⏱️ Agent Execution Timeline")
        self.agents = {}
        
        # Add Overall Progress
        st.write("#### 📊 Overall Progress")
        self.progress_bar = st.progress(0)
        self.progress_text = st.empty()
        
        # Add AI Planner Decision
        self.planner_decision_ph = st.empty()
        
        # Initialize placeholders
        self.coordinator_ph = st.empty()
        self.planner_ph = st.empty()
        self.dataset_ph = st.empty()
        self.eda_ph = st.empty()
        self.ml_ph = st.empty()
        
        # Map agent names to their placeholders
        self.ph_map = {
            "Coordinator Agent": self.coordinator_ph,
            "AI Planner": self.planner_ph,
            "Dataset Agent": self.dataset_ph,
            "EDA Agent": self.eda_ph,
            "ML Advisor": self.ml_ph
        }
        
        # Initial Pending states
        for agent_name in self.ph_map.keys():
            self.agents[agent_name] = {
                'start_time': None,
                'end_time': None,
                'status': "Pending",
                'completed': False
            }
            self._render_agent(agent_name)

    def _format_time(self, ts):
        if not ts:
            return "N/A"
        return datetime.fromtimestamp(ts).strftime('%H:%M:%S')

    def _render_agent(self, agent_name):
        agent_data = self.agents[agent_name]
        ph = self.ph_map.get(agent_name)
        if not ph:
            return
            
        status = agent_data['status']
        start_ts = agent_data['start_time']
        end_ts = agent_data['end_time']
        
        # Calculate duration
        duration_str = ""
        if start_ts:
            current_end = end_ts if end_ts else time.time()
            duration = current_end - start_ts
            duration_str = f" ({duration:.2f}s)"
            
        start_str = self._format_time(start_ts)
        end_str = self._format_time(end_ts)
        
        if status == "Pending":
            with ph.container():
                st.markdown(f"**⏳ {agent_name}** - Pending")
        elif status == "Running...":
            label = f"🏃 {agent_name} | Status: Running...{duration_str}"
            with ph.status(label, state="running"):
                st.write(f"**Start Time:** {start_str}")
                st.write("Executing analysis tasks...")
        elif status == "Completed":
            label = f"✅ {agent_name} | Status: Completed{duration_str}"
            with ph.status(label, state="complete"):
                st.write(f"**Start Time:** {start_str}")
                st.write(f"**End Time:** {end_str}")
                st.write(f"**Duration:** {duration_str.strip()}")
        elif status == "Failed":
            label = f"❌ {agent_name} | Status: Failed{duration_str}"
            with ph.status(label, state="error"):
                st.write(f"**Start Time:** {start_str}")
                st.write(f"**End Time:** {end_str}")
                st.write(f"**Duration:** {duration_str.strip()}")

    def update_agent(self, agent_name, new_status):
        """
        Updates the status of a specific agent.
        """
        if agent_name not in self.agents:
            return
            
        agent_data = self.agents[agent_name]
        
        if new_status == "Running...":
            if not agent_data['start_time']:
                agent_data['start_time'] = time.time()
            agent_data['status'] = "Running..."
        elif new_status == "Completed":
            if not agent_data['end_time']:
                agent_data['end_time'] = time.time()
            agent_data['status'] = "Completed"
            agent_data['completed'] = True
        elif new_status == "Failed":
            if not agent_data['end_time']:
                agent_data['end_time'] = time.time()
            agent_data['status'] = "Failed"
            agent_data['completed'] = True
            
        self._render_agent(agent_name)
        
        # Update progress bar
        total_agents = len(self.agents)
        completed_agents = sum(1 for data in self.agents.values() if data['completed'])
        progress_percentage = int((completed_agents / total_agents) * 100)
        self.progress_bar.progress(progress_percentage)
        self.progress_text.text(f"{completed_agents}/{total_agents} Agents Completed")
        
    def complete_all(self):
        """
        Mark any currently running agents as completed.
        """
        for agent_name, data in self.agents.items():
            if data['status'] == "Running...":
                self.update_agent(agent_name, "Completed")
                
    def update_planner_decision(self, problem_type: str, workflow_path: str):
        """
        Updates the UI with the Planner's decision, hiding prompts.
        """
        with self.planner_decision_ph.container():
            st.info(f"**🧠 AI Planner Decision**\n\nDataset detected as **{problem_type}**. Selected workflow:\n\n`{workflow_path}`")
