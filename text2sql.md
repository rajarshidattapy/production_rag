# GuardQL 🛡️

**Safe Text-to-SQL with Guardrails.**

GuardQL converts natural language into SQL while enforcing multiple safety layers to prevent destructive queries, hallucinations, and unintended database access. Instead of blindly executing AI-generated SQL, GuardQL validates, scores, and audits every query before execution.

### Tech Stack

* Python
* Claude API
* FastAPI
* SQLAlchemy
* PostgreSQL
* sqlglot
* Pydantic

### How It Works

1. **Schema-Aware Generation**
   Feed the LLM your database schema along with the user's question.

2. **SQL Validation & Guardrails**
   Parse the generated SQL using `sqlglot` and block destructive operations such as `DROP`, `DELETE`, `UPDATE`, and other unsafe statements.

3. **Sandbox Execution**
   Execute queries against a read-only database replica before touching production systems.

4. **Confidence Scoring**
   Score the generated SQL and require user confirmation for low-confidence queries.

5. **Auditable Results**
   Return both the query results and the generated SQL so users can verify exactly what was executed.

### Why GuardQL?

* 🛡️ Prevents destructive SQL execution
* 🔍 Fully auditable query generation
* 📊 Confidence-aware execution pipeline
* ⚡ Lightweight and easy to integrate
* 🤖 Production-ready Text-to-SQL architecture

> AI-generated SQL should be explainable, verifiable, and safe by default.

### Thought:
- **01** Feed the model your schema plus the user question -
- **02** Parse the generated SQL with sqlglot, block anything destructive -
- **03** Run read-only against a sandboxed replica first -
- **04** Attach a confidence score, confirm before low-confidence runs -
- **05** Return the results plus the SQL so users can audit it
