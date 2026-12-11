"""Terminal demo: run the agent; you approve or reject HITL actions with y/n.
Usage: python -m src.agent.run_agent ["your goal"]"""
import json
import sys

from src.agent import store
from src.agent.agent import ReActAgent

GOAL = ("Find the 3 North-region customers with the highest total revenue_inr in 2025, "
        "check the churn risk of each, draft and send a short retention email to the one "
        "with the highest churn risk, update their CRM status to 'contacted', and "
        "create a summary report.")


def main():
    goal = " ".join(sys.argv[1:]) or GOAL
    agent = ReActAgent()
    print(f"GOAL: {goal}\n")
    r, shown = agent.run(goal), 0
    while True:
        for s in r["steps"][shown:]:
            print(f"[{s['step']}] THOUGHT: {s['thought'][:160]}")
            print(f"    ACTION: {s['action']} {json.dumps(s['args'], default=str)[:160]}")
            print(f"    OBSERVATION: {json.dumps(s.get('observation'), default=str)[:200]}\n")
        shown = len(r["steps"])
        if r["status"] != "waiting_approval":
            break
        p = r["pending_actions"][0]
        print(f">>> HUMAN APPROVAL NEEDED (risk={p['risk']}): {p['tool']} "
              f"{json.dumps(p['args'], default=str)}")
        answer = input(">>> Approve? (y/n): ").strip().lower()
        r = agent.resume(p["action_id"], answer == "y", by="abinesh")
        shown -= 1          # re-print the step whose observation changed

    print(f"STATUS: {r['status']} | tokens: {r['tokens']} | cost: ${r['cost_usd']}")
    print(f"FINAL ANSWER: {r['final_answer']}\n\nAUDIT LOG:")
    for row in store.get_audit(r["run_id"]):
        print(f"  {row['ts']:%H:%M:%S}  {row['event']}")


if __name__ == "__main__":
    main()