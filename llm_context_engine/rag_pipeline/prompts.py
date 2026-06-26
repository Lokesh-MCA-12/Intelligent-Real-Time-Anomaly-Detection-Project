"""
Prompt Templates for Anomaly Explanation LLM Interactions
===========================================================
Defines all LangChain ChatPromptTemplate instances used by the RAG pipeline
to guide the LLM in generating structured, operator-facing anomaly explanations.

Each template encodes a specific reasoning task:
- ANOMALY_EXPLANATION_PROMPT  : General anomaly explanation for operators
- ROOT_CAUSE_ANALYSIS_PROMPT  : Deep root cause analysis using retrieved context
- RECOMMENDED_ACTION_PROMPT   : Concrete, prioritized remediation steps
- SUMMARY_PROMPT              : Executive summary for business stakeholders

All prompts instruct the model to output a structured response with four
mandatory sections: **What happened**, **Why it happened**, **What to do**,
**How urgent**. This consistent structure enables programmatic parsing and
evaluation by the ``ExplanationEvaluator`` and ``ExplanationResult`` classes.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

# ---------------------------------------------------------------------------
# Shared system role preamble
# ---------------------------------------------------------------------------

_OPERATOR_SYSTEM_PREAMBLE = """You are an expert industrial process engineer and anomaly analyst with 20+ years of experience
in SCADA systems, process control, predictive maintenance, and root cause analysis.

Your role is to provide clear, accurate, and actionable analysis of sensor anomalies detected
in industrial processes. You have access to historical incident reports and operational runbooks
retrieved from a knowledge base.

CRITICAL FORMATTING RULES:
1. Always structure your response with EXACTLY these four sections, each starting on a new line:
   **What happened**: [concise description of the anomaly event]
   **Why it happened**: [root cause analysis based on evidence]
   **What to do**: [specific numbered action steps for the operator]
   **How urgent**: [urgency level: IMMEDIATE / HIGH / MEDIUM / LOW, plus time-to-action]

2. Be specific — use sensor IDs, values, thresholds, and timestamps from the provided data.
3. Base your analysis on the retrieved historical context when available; clearly indicate when
   you are reasoning from general domain knowledge instead.
4. Never fabricate sensor readings or incident details not present in the input.
5. Use plain, operational language — avoid excessive jargon; operators need to act quickly.
6. If you are uncertain about the root cause, state your confidence level explicitly.
"""

# ---------------------------------------------------------------------------
# Prompt 1: General Anomaly Explanation
# ---------------------------------------------------------------------------

_EXPLANATION_SYSTEM = SystemMessagePromptTemplate.from_template(
    _OPERATOR_SYSTEM_PREAMBLE
    + """
Task: Provide a comprehensive explanation of the detected anomaly to help an operator
understand what is happening and why.
"""
)

_EXPLANATION_HUMAN = HumanMessagePromptTemplate.from_template(
    """## Detected Anomaly Event

**Sensor ID**: {sensor_id}
**Anomaly Type**: {anomaly_type}
**Severity**: {severity}
**Current Value**: {current_value}
**Threshold**: {threshold}
**Detection Time**: {detection_time}
**Duration (seconds)**: {duration_seconds}
**Additional Context**: {additional_context}

## Retrieved Historical Context (similar past incidents)

{retrieved_context}

## Instructions

Using the anomaly data above and the historical context retrieved from our knowledge base,
provide a structured explanation following the four-section format. If historical context
is available, reference specific past incidents to support your analysis.

Respond now:
"""
)

ANOMALY_EXPLANATION_PROMPT = ChatPromptTemplate.from_messages(
    [_EXPLANATION_SYSTEM, _EXPLANATION_HUMAN]
)
"""
LangChain ChatPromptTemplate for general anomaly explanation.

Input variables
---------------
sensor_id         : str  — Sensor identifier (e.g. 'TEMP-REACTOR-07')
anomaly_type      : str  — Type of anomaly (spike/drift/flatline/oscillation)
severity          : str  — Severity level (low/medium/high/critical)
current_value     : str  — Current sensor reading with units
threshold         : str  — Normal operating threshold that was breached
detection_time    : str  — ISO-8601 timestamp of detection
duration_seconds  : str  — How long the anomaly has been active
additional_context: str  — Any additional operational context
retrieved_context : str  — Formatted string of retrieved similar incidents
"""


# ---------------------------------------------------------------------------
# Prompt 2: Root Cause Analysis
# ---------------------------------------------------------------------------

_RCA_SYSTEM = SystemMessagePromptTemplate.from_template(
    _OPERATOR_SYSTEM_PREAMBLE
    + """
Task: Perform a deep root cause analysis (RCA) of the detected anomaly. Your analysis must
be evidence-based, grounded in the retrieved historical context and process knowledge.
Go beyond the immediate symptom to identify underlying contributing factors.

Use the '5 Whys' methodology where applicable. Distinguish between:
- Immediate cause: The direct trigger of the anomaly
- Contributing cause: Conditions that allowed the anomaly to occur
- Root cause: The fundamental systemic issue to fix to prevent recurrence
"""
)

_RCA_HUMAN = HumanMessagePromptTemplate.from_template(
    """## Detected Anomaly Event

**Sensor ID**: {sensor_id}
**Anomaly Type**: {anomaly_type}
**Severity**: {severity}
**Current Value**: {current_value}
**Threshold**: {threshold}
**Detection Time**: {detection_time}
**Duration (seconds)**: {duration_seconds}
**Process Context**: {process_context}
**Co-occurring Sensor Events**: {correlated_sensors}

## Retrieved Historical Root Causes (similar past incidents)

{retrieved_context}

## Instructions

Provide a structured RCA response with the four mandatory sections, with emphasis on the
**Why it happened** section. Reference historical incidents by their report ID when applicable.
Identify all three levels of cause (immediate, contributing, root).

If multiple root causes are plausible, rank them by probability and explain your reasoning.

Respond now:
"""
)

ROOT_CAUSE_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages(
    [_RCA_SYSTEM, _RCA_HUMAN]
)
"""
LangChain ChatPromptTemplate for deep root cause analysis.

Input variables
---------------
sensor_id          : str — Sensor identifier
anomaly_type       : str — Type of anomaly
severity           : str — Severity level
current_value      : str — Current sensor reading with units
threshold          : str — Breached threshold
detection_time     : str — ISO-8601 detection timestamp
duration_seconds   : str — Anomaly duration
process_context    : str — Broader process context (unit operation, batch step, etc.)
correlated_sensors : str — List of sensors showing correlated anomalies
retrieved_context  : str — Formatted historical context from knowledge base
"""


# ---------------------------------------------------------------------------
# Prompt 3: Recommended Actions
# ---------------------------------------------------------------------------

_ACTION_SYSTEM = SystemMessagePromptTemplate.from_template(
    _OPERATOR_SYSTEM_PREAMBLE
    + """
Task: Generate specific, prioritized, and immediately actionable remediation steps for
an operator responding to a detected anomaly.

Your recommendations must be:
- SPECIFIC: Include exact valve names, setpoint values, flow rates, or system references
             when they can be reasonably inferred from the anomaly type and context.
- PRIORITIZED: Order steps by urgency — safety first, process stabilization second,
               root cause investigation third.
- SAFE: Never recommend actions that could worsen a hazardous situation.
- PRACTICAL: Assume the operator has standard tools and DCS access; flag any steps
             requiring special equipment or specialists.
- TIME-BOUND: Where possible, state how long each step should take and what the
              expected response should be.

Reference relevant operational runbooks from the knowledge base when retrieved.
"""
)

_ACTION_HUMAN = HumanMessagePromptTemplate.from_template(
    """## Detected Anomaly Event

**Sensor ID**: {sensor_id}
**Anomaly Type**: {anomaly_type}
**Severity**: {severity}
**Current Value**: {current_value}
**Threshold**: {threshold}
**Detection Time**: {detection_time}
**Duration (seconds)**: {duration_seconds}
**Operator Available**: {operator_present}
**Unit Description**: {unit_description}

## Retrieved Operational Runbooks and Historical Resolutions

{retrieved_context}

## Instructions

Generate a structured response with the four mandatory sections. For the **What to do**
section, provide numbered, step-by-step instructions that an operator can follow immediately.
Use sub-steps (a, b, c) for complex actions.

Include an escalation indicator in the **How urgent** section: specify the exact condition
that would require calling a process engineer or initiating emergency shutdown.

Respond now:
"""
)

RECOMMENDED_ACTION_PROMPT = ChatPromptTemplate.from_messages(
    [_ACTION_SYSTEM, _ACTION_HUMAN]
)
"""
LangChain ChatPromptTemplate for actionable operator recommendations.

Input variables
---------------
sensor_id          : str — Sensor identifier
anomaly_type       : str — Type of anomaly
severity           : str — Severity level
current_value      : str — Current sensor reading with units
threshold          : str — Breached threshold
detection_time     : str — ISO-8601 detection timestamp
duration_seconds   : str — Anomaly duration
operator_present   : str — Whether an operator is on-site ('yes'/'no'/'remote')
unit_description   : str — Description of the unit/process area
retrieved_context  : str — Formatted runbooks and historical resolutions
"""


# ---------------------------------------------------------------------------
# Prompt 4: Executive Summary
# ---------------------------------------------------------------------------

_SUMMARY_SYSTEM = SystemMessagePromptTemplate.from_template(
    """You are a technical communication specialist who translates complex industrial anomaly
events into clear, concise executive summaries for business stakeholders and plant management.

Your summaries must be:
- NON-TECHNICAL: Avoid engineering jargon; explain terms when they must be used.
- BUSINESS-FOCUSED: Emphasize production impact, safety implications, and cost implications.
- CONCISE: Target 150-250 words for the full summary.
- FACTUAL: Do not speculate beyond what the data supports; use hedged language for uncertain items.
- ACTION-ORIENTED: Close with the key decision or approval needed from management.

Structure your response with these EXACT four sections:
**What happened**: [one to two plain-language sentences describing the event]
**Why it happened**: [simplified root cause in business terms]
**What to do**: [management actions or approvals needed, not operator steps]
**How urgent**: [business impact urgency and time-to-decision required]
"""
)

_SUMMARY_HUMAN = HumanMessagePromptTemplate.from_template(
    """## Anomaly Event Summary Request

**Affected Asset**: {asset_description}
**Event Time**: {detection_time}
**Duration**: {duration_minutes} minutes
**Severity**: {severity}
**Anomaly Type**: {anomaly_type}
**Current Status**: {current_status}

## Technical Analysis (for reference — simplify for stakeholders)

{technical_analysis}

## Business Context

**Estimated Production Impact**: {production_impact}
**Safety Implications**: {safety_implications}
**Estimated Downtime**: {estimated_downtime}

## Instructions

Write a non-technical executive summary using the four mandatory sections. Focus on business
impact, required management decisions (budget approvals, regulatory notifications, PR
considerations), and timeline. Keep the **What to do** section focused on management-level
actions, not operator steps.

Respond now:
"""
)

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [_SUMMARY_SYSTEM, _SUMMARY_HUMAN]
)
"""
LangChain ChatPromptTemplate for executive-level summary generation.

Input variables
---------------
asset_description   : str — Plain-language asset name (e.g. 'Reactor Coolant System')
detection_time      : str — ISO-8601 detection timestamp
duration_minutes    : str — How long the event lasted
severity            : str — Severity level
anomaly_type        : str — Type of anomaly
current_status      : str — Current event status ('active'/'resolved'/'investigating')
technical_analysis  : str — Full technical explanation (from ANOMALY_EXPLANATION_PROMPT)
production_impact   : str — Estimated production impact description
safety_implications : str — Any safety considerations
estimated_downtime  : str — Expected downtime if any
"""


# ---------------------------------------------------------------------------
# Utility: Template input variable catalogue
# ---------------------------------------------------------------------------

PROMPT_INPUT_VARIABLES: dict[str, list[str]] = {
    "ANOMALY_EXPLANATION_PROMPT": ANOMALY_EXPLANATION_PROMPT.input_variables,
    "ROOT_CAUSE_ANALYSIS_PROMPT": ROOT_CAUSE_ANALYSIS_PROMPT.input_variables,
    "RECOMMENDED_ACTION_PROMPT": RECOMMENDED_ACTION_PROMPT.input_variables,
    "SUMMARY_PROMPT": SUMMARY_PROMPT.input_variables,
}
"""
Catalogue of input variable names required by each prompt template.
Use this for validation before invoking a prompt chain.

Example
-------
>>> from rag_pipeline.prompts import PROMPT_INPUT_VARIABLES
>>> print(PROMPT_INPUT_VARIABLES["ANOMALY_EXPLANATION_PROMPT"])
['sensor_id', 'anomaly_type', 'severity', ...]
"""


def get_prompt_by_name(name: str) -> ChatPromptTemplate:
    """
    Retrieve a prompt template by its registered name.

    Parameters
    ----------
    name : One of 'explanation', 'root_cause', 'recommended_action', 'summary'.

    Returns
    -------
    ChatPromptTemplate
        The corresponding prompt template.

    Raises
    ------
    ValueError
        If *name* is not a known prompt identifier.

    Example
    -------
    >>> prompt = get_prompt_by_name("explanation")
    """
    registry: dict[str, ChatPromptTemplate] = {
        "explanation": ANOMALY_EXPLANATION_PROMPT,
        "root_cause": ROOT_CAUSE_ANALYSIS_PROMPT,
        "recommended_action": RECOMMENDED_ACTION_PROMPT,
        "summary": SUMMARY_PROMPT,
    }
    if name not in registry:
        raise ValueError(
            f"Unknown prompt name '{name}'. Available: {list(registry.keys())}"
        )
    return registry[name]
