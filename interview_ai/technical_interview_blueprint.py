"""
Day 46 - Technical Interview System Design
==========================================
Zecpath AI Recruitment Platform: the technical round that follows the HR interview of Days 33-45.

Designs a scalable AI that conducts role-based technical interviews. One file covers the three Day 46
deliverables:

  1) Technical interview AI blueprint  -> COMPONENTS, SECTIONS, BANDS, ROLES, plan_interview()
       Interview structure (introduction, experience-based, conceptual, scenario-based, wrap-up);
       experience-based logic (0-2 yrs basics, 3-5 intermediate, 5+ advanced/system design) on
       role-relevant years; role -> skill-domain mapping (MERN, Java, DevOps, Data Analyst,
       Frontend React) with a resolver for job titles it has not seen; quotas and time budgets.
  2) Question hierarchy model          -> DOMAINS, SCENARIOS, EXPERIENCE_TEMPLATES, QuestionHierarchy
       Role -> skill domain -> topic -> question (type x difficulty L1-L5) -> probe and key points.
       Topics carry prerequisites, so a weak answer steps down to the concept underneath it.
  3) Interview flow design             -> STATES, MACRO_TRANSITIONS, TURN_TRANSITIONS, InterviewFSM
       Section, interrupt and terminal states; the turn loop (ask, listen, evaluate, probe, next);
       difficulty progression rules P1-P7 (inside a section), E1 and S1-S4 (across sections).

The design runs end to end: TechnicalInterviewSession drives the state machine with a simulated
candidate (latent-ability model) or a person at the console, and validate() checks the design on
600 simulated interviews (state machine, time budget, coverage, level recovery, determinism).

Answers are graded by a provisional key-point signal (AnswerSignal). Day 47's technical scoring
engine replaces it behind the same interface; Day 48 (behaviour) and Day 49 (integrity) plug in
through the behavior_note and integrity_alert events.

Reuses, loaded by path and never modified: Day 9 skill dictionary (skill synonyms, MERN/MEAN stack
expansion), Day 10 experience parser (resume roles and dates) and the Day 45 handover JSON (the
candidates the HR round advanced on a technical requisition). Each one is optional: a missing file
falls back to a built-in equivalent and is reported in the JSON. Pure standard library.

Usage
-----
  python technical_interview_blueprint.py                  # build -> technical_interview_blueprint.json
  python technical_interview_blueprint.py --plan java_backend --years 4
  python technical_interview_blueprint.py --simulate devops_engineer --years 6 --theta 3.5 --seed 7
  python technical_interview_blueprint.py --interview mern_fullstack --years 1.5   # answer at the console
  python technical_interview_blueprint.py --resolve "Site Reliability Engineer" --jd "Kubernetes, AWS"
  python technical_interview_blueprint.py --bank react | --validate 40 | --selftest

Exit codes: 0 success, 1 a self-test or validation check failed, 2 setup error.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import statistics
import sys
from dataclasses import dataclass
from datetime import date

VERSION = "1.0.0"
OUT_FILE = "technical_interview_blueprint.json"
SCHEMA_ID = "zecpath/technical-interview-blueprint/1.0"
AS_OF = date(2026, 10, 2)        # 'Present' in a resume means this date, so durations and the JSON do not drift
DAY9_FILE = ("parsers", "skill_dictionary.py")
DAY10_FILE = ("parsers", "experience_engine.py")
DAY45_FILE = ("data", "interview_ai_data", "day_45", "hr_interview_demo_handover.json")

CONFIG = {
    "band_edges": [3.0, 5.0],        # relevant years: [0,3) junior, [3,5) mid, [5,inf) senior
    "boundary_years": 0.5,           # this close below the next band -> window gets one stretch level
    "relevance": {"same_family": 1.0, "generic_with_core_skills": 1.0, "technical_other": 0.5,
                  "non_technical": 0.0, "intern_factor": 0.5, "core_skills_needed": 2},
    "minutes": {"intro": 3.0, "wrap": 3.0, "experience": 4.0, "conceptual_base": 1.5, "per_level": 0.5,
                "stage_base": 2.0, "probe": 1.5, "nudge": 0.5, "clarify": 0.3},
    "stages_for_level": {1: 2, 2: 2, 3: 3, 4: 3, 5: 4},
    "budget": {"slack": 0.10, "round_to": 5, "section_slack_min": 2.0, "hard_grace_min": 5.0},
    "limits": {"clarifications": 2, "nudges": 1, "device_retries": 2, "breaks": 1, "pause_max_min": 10.0,
               "no_answer_streak": 3, "probes_per_interview": 4, "weak_stages_stop": 2},
    "weights": {"template": 0.8, "jd_evidence": 0.2, "min_domain": 0.049, "title": 0.4, "skills": 0.6},
    "signal": {"strong_coverage": 0.75, "strong_words": 20, "adequate_coverage": 0.4, "min_words": 3},
    "estimator": {"slope": 2.2, "prior_sd": 1.0, "grid_step": 0.05, "stage_weight": 0.7,
                  "interval": 0.8, "flag_margin": 0.5},
    "validation": {"per_cell": 40, "theta_sd": 1.0, "domain_sd": 0.35},
}
GRADES = ("strong", "adequate", "weak", "no_answer")
GRADE_POINTS = {"strong": 1.0, "adequate": 0.6, "weak": 0.25, "no_answer": 0.0}


# ---------------------------------------------------------------------------
# 1) Blueprint: interview structure, difficulty levels, experience bands (deliverable 1)
# ---------------------------------------------------------------------------
SECTIONS = {
    "INTRODUCTION": {"name": "Introduction", "scored": False, "types": ["intro"],
                     "purpose": "settle the candidate, confirm the stack they use, explain the format"},
    "EXPERIENCE": {"name": "Experience-based questions", "scored": True, "types": ["experience"],
                   "purpose": "verify the depth behind resume claims: own work, decisions, incidents"},
    "CONCEPTUAL": {"name": "Conceptual questions", "scored": True, "types": ["conceptual"],
                   "purpose": "knowledge across the role's skill domains at adaptive difficulty L1-L5"},
    "SCENARIO": {"name": "Scenario-based problems", "scored": True, "types": ["scenario"],
                 "purpose": "staged problems (build, debug, design); seniors always get a system design"},
    "WRAP_UP": {"name": "Wrap-up", "scored": False, "types": ["wrap"],
                "purpose": "candidate questions, next steps, close"},
}
SECTION_ORDER = list(SECTIONS)

LEVELS = {
    1: {"name": "Fundamentals", "bloom": "Remember / Understand",
        "expects": "defines the concept correctly and gives a simple example"},
    2: {"name": "Applied", "bloom": "Apply",
        "expects": "uses it correctly in a routine task and knows the common mistakes"},
    3: {"name": "Intermediate", "bloom": "Analyze",
        "expects": "explains how it works inside, compares options, debugs non-trivial cases"},
    4: {"name": "Advanced", "bloom": "Evaluate",
        "expects": "chooses between designs under constraints and justifies the trade-off"},
    5: {"name": "Expert / system design", "bloom": "Create",
        "expects": "designs a system at scale, anticipates failure modes and how it evolves"},
}

BANDS = {
    "junior": {"name": "Junior", "brief": "0-2 yrs -> basics", "years": [0.0, 3.0], "bar": 2, "window": [1, 3],
               "quota": {"INTRODUCTION": 1, "EXPERIENCE": 2, "CONCEPTUAL": 6, "SCENARIO": 1, "WRAP_UP": 1},
               "design_shift": 0.0, "scenario_plan": [2],
               "focus": "fundamentals and applied basics; a small build or debug problem; no system design"},
    "mid": {"name": "Mid-level", "brief": "3-5 yrs -> intermediate", "years": [3.0, 5.0], "bar": 3, "window": [2, 4],
            "quota": {"INTRODUCTION": 1, "EXPERIENCE": 2, "CONCEPTUAL": 5, "SCENARIO": 2, "WRAP_UP": 1},
            "design_shift": 0.10, "scenario_plan": [3, 3],
            "focus": "internals, comparisons and troubleshooting; component design as the stretch"},
    "senior": {"name": "Senior", "brief": "5+ yrs -> advanced / system design", "years": [5.0, None], "bar": 4,
               "window": [3, 5],
               "quota": {"INTRODUCTION": 1, "EXPERIENCE": 3, "CONCEPTUAL": 3, "SCENARIO": 2, "WRAP_UP": 1},
               "design_shift": 0.20, "scenario_plan": [4, 5],
               "focus": "trade-offs, architecture decisions and leadership; a system design problem always"},
}

PROGRESSION_RULES = {
    "P1": "strong answer -> next conceptual question one level up (capped at the window ceiling)",
    "P2": "adequate answer -> same level, next topic",
    "P3": "weak answer, then the simplifying probe is answered adequately -> same level (once in a row)",
    "P4": "weak answer and weak probe, or a second weak answer in a row -> one level down; "
          "prefer a prerequisite topic next",
    "P5": "no answer or skipped -> one level down, change topic",
    "P6": "strong answer at the window ceiling -> stay; counted as 'above band' evidence",
    "P7": "3 consecutive no-answers in scored sections -> early stop (wrap-up, interview flagged)",
    "E1": "experience answer only adequate -> one 'deepen' probe to separate real depth from rehearsal",
    "S1": "first scenario at the level the conceptual section reached (min L2; seniors max L4)",
    "S2": "senior band: the last scenario is always an L5 system design problem",
    "S3": "next scenario one level up after a strong scenario, one down after a weak one",
    "S4": "stop a scenario after 2 consecutive weak stages; a weak stage gets one hint first",
}

COMPONENTS = [
    ("Role resolver", "resolve_role()",
     "job title + JD text -> role template and domain weights (Day 9 skill dictionary)"),
    ("Candidate profiler", "effective_experience()",
     "resume roles (Day 10 parser) -> role-relevant years and claimed skills"),
    ("Experience logic", "experience_band()",
     "relevant years -> band, level window, start level, boundary stretch"),
    ("Interview planner", "plan_interview()",
     "band + weights -> section quotas, domain allocation, time budget, deadlines"),
    ("Question hierarchy", "QuestionHierarchy",
     "role -> domain -> topic -> question -> probes; validation and coverage"),
    ("Question selector", "select_conceptual(), select_scenario()",
     "next item for (domain, level); nearest-level fallback; exposure rotation"),
    ("Progression policy", "Staircase, scenario_level()",
     "difficulty rules P1-P7 inside a section, E1 and S1-S4 across sections"),
    ("Flow controller", "InterviewFSM",
     "section, interrupt and terminal states; turn loop; guards; full trace"),
    ("Answer signal (Day 47 hook)", "AnswerSignal, keypoint_signal()",
     "grade per answer: strong / adequate / weak / no_answer"),
    ("Behaviour and integrity hooks", "behavior_note, integrity_alert",
     "Day 48 notes are logged; a high Day 49 alert escalates to a person"),
    ("Evidence and level estimate", "LevelEstimator, evidence records",
     "per-answer evidence and a level estimate with an 80% interval for scoring"),
]


# ---------------------------------------------------------------------------
# 2) Roles and skill domains (role -> skill domain mapping)
# ---------------------------------------------------------------------------
ROLES = {
    "mern_fullstack": {
        "title": "MERN Full-Stack Developer", "family": "web",
        "stack": "the MERN stack (MongoDB, Express, React, Node.js)",
        "aliases": ["mern", "mern stack", "mean stack", "full stack developer", "full-stack developer",
                    "full stack javascript", "javascript developer", "node developer", "node.js developer",
                    "web developer", "web development"],
        "weights": {"js_core": 0.20, "react": 0.25, "node_express": 0.25, "mongodb": 0.20, "web_fundamentals": 0.10},
        "must_cover": ["react", "node_express", "mongodb"], "design_domain": "system_design"},
    "java_backend": {
        "title": "Java Backend Developer", "family": "backend",
        "stack": "Java and Spring Boot",
        "aliases": ["java developer", "java engineer", "java backend", "backend java", "spring boot developer",
                    "j2ee developer"],
        "weights": {"java_core": 0.25, "java_concurrency": 0.15, "spring": 0.30, "sql_databases": 0.20,
                    "web_fundamentals": 0.10},
        "must_cover": ["java_core", "spring", "sql_databases"], "design_domain": "system_design"},
    "devops_engineer": {
        "title": "DevOps Engineer", "family": "infrastructure",
        "stack": "Linux, CI/CD, containers, Kubernetes and the cloud",
        "aliases": ["devops", "devops engineer", "site reliability", "sre", "platform engineer", "cloud engineer",
                    "infrastructure engineer", "build and release", "release engineer"],
        "weights": {"linux_scripting": 0.15, "cicd": 0.20, "containers": 0.15, "kubernetes": 0.20,
                    "cloud_iac": 0.20, "observability": 0.10},
        "must_cover": ["cicd", "kubernetes", "cloud_iac"], "design_domain": "system_design"},
    "data_analyst": {
        "title": "Data Analyst", "family": "data",
        "stack": "SQL, Python and BI tools",
        "aliases": ["data analyst", "bi analyst", "business intelligence", "analytics", "reporting analyst",
                    "product analyst", "insights analyst"],
        "weights": {"sql_databases": 0.35, "python_data": 0.25, "statistics": 0.20, "bi_visualization": 0.20},
        "must_cover": ["sql_databases", "statistics"], "design_domain": None},
    "frontend_react": {
        "title": "Frontend React Developer", "family": "web",
        "stack": "JavaScript, TypeScript and React",
        "aliases": ["frontend", "front-end", "frontend developer", "front end developer", "frontend engineer",
                    "react developer", "react.js developer", "ui developer", "ui engineer"],
        "weights": {"js_core": 0.35, "react": 0.45, "web_fundamentals": 0.20},
        "must_cover": ["js_core", "react"], "design_domain": None},
}

# Skills not in the Day 9 dictionary, added to the lookup in memory (Day 9 itself is not modified).
EXTRA_SKILLS = {
    "Redux": ["redux toolkit"], "Next.js": ["nextjs", "next js"], "Mongoose": [], "HTML": ["html5"],
    "CSS": ["css3", "tailwind", "sass"], "HTTP": ["http/2", "https"],
    "OAuth": ["oauth2", "oauth 2.0", "openid connect", "oidc"],
    "Spring Boot": ["spring", "springboot", "spring framework", "spring mvc"],
    "Hibernate": ["jpa", "spring data jpa"],
    "Multithreading": ["concurrency", "multi-threading", "java concurrency"],
    "Linux": ["unix", "ubuntu", "rhel", "centos"], "Bash": ["shell scripting", "shell script", "bash scripting"],
    "Jenkins": [], "GitHub Actions": [], "GitLab CI": ["gitlab-ci"],
    "CI/CD": ["cicd", "continuous integration", "continuous delivery", "continuous deployment"],
    "Helm": [], "Terraform": ["infrastructure as code"], "Ansible": [], "Azure": ["microsoft azure"],
    "GCP": ["google cloud"], "Prometheus": [], "Grafana": [], "ELK": ["elasticsearch", "kibana", "logstash"],
    "Monitoring": ["observability", "alerting"], "pandas": [], "NumPy": [],
    "Statistics": ["statistical analysis", "hypothesis testing", "regression analysis"],
    "A/B Testing": ["ab testing", "experimentation"], "Power BI": ["powerbi", "power-bi"], "Tableau": [],
    "Excel": ["ms excel", "advanced excel"], "Data Visualization": ["data visualisation", "dashboards"],
    "System Design": ["distributed systems", "scalability"], "Microservices": ["microservice"],
    "Kafka": ["apache kafka"], "Redis": [],
}
FALLBACK_STACKS = {"MERN": ["MongoDB", "Express.js", "React", "Node.js"],
                   "MEAN": ["MongoDB", "Express.js", "Angular", "Node.js"]}
FALLBACK_SKILLS = {"JavaScript": ["js", "ecmascript"], "TypeScript": ["ts"], "React": ["reactjs", "react.js"],
                   "Node.js": ["node", "nodejs"], "Express.js": ["express", "expressjs"], "MongoDB": ["mongo"],
                   "Java": ["core java", "j2ee"], "SQL": ["mysql", "postgresql"], "Docker": [],
                   "Kubernetes": ["k8s"], "AWS": ["amazon web services"], "Git": ["github", "gitlab"],
                   "REST API": ["restful api", "rest apis"], "Python": ["python3"]}


# ---------------------------------------------------------------------------
# 3) Question hierarchy data: domain -> topic -> question (deliverable 2)
# ---------------------------------------------------------------------------
# Conceptual question: (qid, topic, level, text, key points, simplifying probe). A key point is
# 'label|alternative|alternative': the label is shown to reviewers, any alternative counts as a hit.
DOMAINS = {
    "js_core": {
        "name": "JavaScript & TypeScript core", "skills": ["JavaScript", "TypeScript"],
        "topics": {"js.basics": ("Types, scope and hoisting", []),
                   "js.closures": ("Functions, closures and this", ["js.basics"]),
                   "js.async": ("Event loop, promises and async/await", ["js.closures"]),
                   "js.ts": ("TypeScript typing", ["js.basics"])},
        "questions": [
            ("JS-101", "js.basics", 1, "What is the difference between var, let and const in JavaScript?",
             ["function scope|function-scoped", "block scope|block-scoped", "hoisting|hoisted|temporal dead zone",
              "const cannot be reassigned|cannot reassign|reassign"],
             "Think about a variable declared inside an if block with each keyword. Where can it be used?"),
            ("JS-102", "js.basics", 1, "What is the difference between == and === in JavaScript, and which should you use?",
             ["type coercion|coerce|converts", "strict equality|same type|without conversion", "use ===|prefer ===|triple"],
             "What does 0 == '' return, and why?"),
            ("JS-201", "js.closures", 2, "What is a closure? Give an example of where you would use one.",
             ["inner function|function inside|returns a function", "lexical scope|outer scope|enclosing scope",
              "remembers variables|retains|keeps access|still has access",
              "use case|private|counter|encapsulat|memoiz|callback|factory"],
             "A function returns another function that uses a variable of the first one. What can the inner one still see?"),
            ("JS-202", "js.async", 2, "What is the difference between a callback, a promise and async/await?",
             ["callback nesting|callback hell|nested|pyramid", "promise states|eventual|pending|resolved|rejected",
              "then/catch chaining|then|catch", "async/await on promises|syntactic sugar|built on promises",
              "error handling|try/catch|try catch"],
             "How would you handle an error in each of the three styles?"),
            ("JS-301", "js.async", 3,
             "Explain the JavaScript event loop. In what order do synchronous code, a resolved promise's then "
             "callback and a setTimeout callback run?",
             ["call stack|stack", "microtask queue|microtask|job queue", "macrotask queue|macrotask|task queue|callback queue",
              "order: sync, microtasks, timers|sync code first|before settimeout|then microtasks"],
             "Which queue do promise callbacks go into, compared with timers?"),
            ("JS-302", "js.closures", 3, "How is the value of 'this' decided in JavaScript, and how do arrow functions change it?",
             ["call site|how the function is called|invocation", "bind/call/apply|bind|call|apply",
              "arrow functions use lexical this|lexical this|inherit this|arrow", "new / method call|constructor|method"],
             "What is 'this' inside obj.method() compared with a detached reference to the same method?"),
            ("JS-303", "js.ts", 3,
             "What problems does TypeScript solve, and what is the difference between an interface and a type alias?",
             ["static type checking|static typing|compile time|type checking",
              "interfaces extend and merge|declaration merging|extends", "type alias for unions|union|intersection",
              "types erased at runtime|erased|no runtime"],
             "Which of the two can describe a union such as string | number?"),
            ("JS-401", "js.async", 4,
             "How would you run 100 API calls concurrently but never more than 5 at a time, and handle the ones that fail?",
             ["concurrency limit|pool|semaphore|queue|p-limit", "allSettled vs all|promise.allsettled|allsettled|promise.all",
              "retry with backoff|retry|backoff", "collect failures|failed results|partial results|errors"],
             "What is the difference between Promise.all and Promise.allSettled when one call fails?"),
            ("JS-402", "js.closures", 4,
             "What causes memory leaks in long-running JavaScript applications, and how would you find one?",
             ["retained references|closures holding|references|retained", "listeners/timers not removed|event listener|setinterval|timer",
              "unbounded caches/globals|global|cache|unbounded", "heap snapshot|devtools|profiler|--inspect"],
             "What happens to objects referenced by an event listener that is never removed?"),
            ("JS-501", "js.ts", 5,
             "How would you design shared TypeScript types and validation for a large codebase where the "
             "frontend and backend exchange many API payloads?",
             ["single source of truth|shared package|monorepo", "runtime validation|zod|io-ts|json schema",
              "code generation|openapi|codegen|generate", "versioning|backward compatible|breaking change"],
             "TypeScript types disappear at runtime. How would you still validate incoming data?"),
        ],
    },
    "react": {
        "name": "React", "skills": ["React", "Redux", "Next.js"],
        "topics": {"react.components": ("Components, props and state", ["js.basics"]),
                   "react.hooks": ("Hooks and effects", ["react.components", "js.closures"]),
                   "react.rendering": ("Rendering and performance", ["react.hooks"]),
                   "react.state": ("State management and data fetching", ["react.hooks"]),
                   "react.arch": ("Architecture: SSR, code splitting, scale", ["react.rendering"])},
        "questions": [
            ("RE-101", "react.components", 1, "What is the difference between props and state in React?",
             ["props come from the parent|passed from parent|parent", "state is owned by the component|internal|local",
              "props are read-only|read-only|immutable|cannot change", "state change re-renders|setstate|usestate|re-render"],
             "Which of the two can a component change by itself?"),
            ("RE-102", "react.components", 1, "Why does React need a key prop when rendering a list?",
             ["stable identity|identify|identity|unique", "reconciliation|diffing", "avoid array index|not index|reorder",
              "wrong item updated|state mix-up|wrong item|re-render"],
             "What could go wrong when list items are reordered and React cannot tell them apart?"),
            ("RE-201", "react.hooks", 2, "How does useEffect work, and when do you need a cleanup function?",
             ["runs after render|after render|after the render", "dependency array|dependencies",
              "cleanup function|return a function|cleanup|unsubscribe", "subscriptions/timers|setinterval|timer|listener|subscription"],
             "What happens to a setInterval started in an effect when the component unmounts?"),
            ("RE-202", "react.state", 2,
             "How would you fetch data from an API in a React component and show loading and error states?",
             ["effect or query library|useeffect|react query|swr|tanstack", "loading state|isloading|spinner|loading",
              "error state|catch|error message|error", "cancel stale requests|abort|cancel|race|unmount"],
             "What three states can the screen be in while the request runs?"),
            ("RE-301", "react.rendering", 3,
             "What causes unnecessary re-renders in React, and how do React.memo, useMemo and useCallback help?",
             ["parent re-render/new props|parent re-render|props change|new reference",
              "referential equality|new object|new function|reference", "React.memo|react.memo|memo",
              "memoize values/callbacks|usememo|usecallback|memoiz", "measure first|profiler|measure"],
             "What happens to an inline arrow-function prop every time the parent renders?"),
            ("RE-302", "react.hooks", 3, "What is a stale closure in React hooks, and how do you avoid it?",
             ["captured old value|stale|old value|captured", "dependency array|missing dependency|exhaustive-deps",
              "functional update|functional update|updater|prev =>", "useRef for latest value|useref|ref"],
             "What value of state does a setInterval callback created on the first render see later?"),
            ("RE-401", "react.state", 4,
             "How do you decide between local state, Context and a library such as Redux or React Query in a large app?",
             ["server vs client state|server state|cache", "context for low-frequency data|context|theme|auth",
              "global store|redux|zustand|store", "keep state local|colocate|lift state|local"],
             "Is data loaded from the API the same kind of state as whether a modal is open?"),
            ("RE-402", "react.arch", 4, "How would you improve the load time of a large React single-page app?",
             ["code splitting|lazy|dynamic import|split", "bundle size|bundle analy|tree shaking",
              "server rendering|ssr|server-side rendering|static generation|next.js", "caching/CDN|cdn|cache|compression",
              "measure web vitals|web vitals|lcp|lighthouse|images"],
             "Does the user need all of the JavaScript before they can see the first page?"),
            ("RE-501", "react.arch", 5,
             "How would you structure a React codebase shared by several teams so each can ship independently?",
             ["module boundaries|feature folders|domain|boundaries", "design system|component library|shared ui",
              "micro-frontends/monorepo|micro-frontend|module federation|monorepo",
              "ownership and contracts|ownership|codeowners|contract|versioning"],
             "What has to be shared between the teams, and what should each team own?"),
        ],
    },
    "node_express": {
        "name": "Node.js & Express", "skills": ["Node.js", "Express.js"],
        "topics": {"node.runtime": ("Node runtime and modules", ["js.async"]),
                   "node.express": ("Express, middleware and REST", ["web.http"]),
                   "node.errors": ("Errors, async handling and shutdown", ["node.express"]),
                   "node.scale": ("Performance and scaling", ["node.runtime"])},
        "questions": [
            ("NO-101", "node.runtime", 1, "What is Node.js, and why does it suit servers that do a lot of I/O?",
             ["JavaScript runtime on V8|runtime|v8|outside the browser", "non-blocking I/O|non-blocking|asynchronous|async i/o",
              "event loop / single thread|event loop|single thread|single-threaded", "many concurrent connections|concurrent|many connections"],
             "What does a Node server do while it waits for a database reply?"),
            ("NO-102", "node.express", 1, "What is middleware in Express? Give two examples.",
             ["function (req, res, next)|req, res, next|req res next|function", "calls next()|next",
              "runs in order|order|sequence|pipeline", "examples|logging|auth|body pars|express.json|cors"],
             "What does a middleware function receive, and how does it pass control on?"),
            ("NO-201", "node.errors", 2, "How do you handle errors in Express route handlers, including async ones?",
             ["error middleware (4 args)|error-handling middleware|four arguments|err, req, res, next", "next(err)|next(err|next with",
              "catch async rejections|try/catch|try catch|async wrapper|express 5", "consistent status/body|status code|500|consistent"],
             "What happens to a rejected promise inside a route handler if nobody catches it?"),
            ("NO-202", "node.express", 2, "How would you structure the routes, controllers and services of an Express REST API?",
             ["routers|router", "controllers|controller|handler", "service layer|service|business logic",
              "input validation|validation|joi|zod|validator", "separation for testing|separation|testable|test"],
             "Where should the database calls live so the route handler stays thin?"),
            ("NO-301", "node.runtime", 3,
             "What blocks the Node.js event loop, and how would you handle a CPU-heavy task such as image resizing?",
             ["CPU-bound/synchronous work|cpu-bound|cpu heavy|synchronous|heavy computation",
              "blocks every request|blocks|latency|all requests", "worker threads|worker_threads|worker thread|child process",
              "offload to a queue|queue|offload|separate service"],
             "While a loop runs for two seconds, what happens to the other requests?"),
            ("NO-302", "node.express", 3, "How would you implement JWT authentication for an Express API, and what are the risks?",
             ["sign and verify|sign|verify|secret|private key", "expiry/refresh tokens|expir|short-lived|refresh",
              "safe storage|httponly|cookie|xss|storage", "revocation|revoke|logout|blacklist|rotate"],
             "How does the server know a token is genuine, and what happens if one is stolen?"),
            ("NO-401", "node.scale", 4,
             "How would you scale a Node.js API that saturates one CPU core while traffic keeps growing?",
             ["one process per core|cluster|pm2|multiple processes|per core", "horizontal scaling|horizontal|load balancer|more instances",
              "stateless instances|stateless|session store|redis", "profile the bottleneck|profil|bottleneck|flame graph"],
             "A Node process uses one core by default. How do you use the others?"),
            ("NO-402", "node.errors", 4, "How do you make a Node.js service shut down gracefully during deployments?",
             ["handle SIGTERM|sigterm|signal", "stop accepting connections|server.close|stop accepting|drain",
              "finish in-flight requests|in-flight|finish", "close resources|close db|connections|cleanup",
              "timeout then exit|timeout|force exit|readiness"],
             "What signal does the orchestrator send before it kills the process?"),
            ("NO-501", "node.scale", 5, "How would you design rate limiting for a public Node.js API that runs on many instances?",
             ["shared counter store|redis|shared store|central", "algorithm|token bucket|sliding window|fixed window|leaky bucket",
              "limit key|per user|per ip|api key|per key", "429 + Retry-After|429|retry-after|headers", "edge enforcement|gateway|edge|nginx"],
             "If each instance counts separately, what limit does a client really get?"),
        ],
    },
    "mongodb": {
        "name": "MongoDB", "skills": ["MongoDB", "Mongoose"],
        "topics": {"mongo.model": ("Documents and schema design", []),
                   "mongo.query": ("Queries and indexes", ["mongo.model"]),
                   "mongo.agg": ("Aggregation pipeline", ["mongo.query"]),
                   "mongo.ops": ("Transactions, replication and sharding", ["mongo.query"])},
        "questions": [
            ("MO-101", "mongo.model", 1, "How is a MongoDB document different from a row in a relational table?",
             ["JSON-like BSON document|json|bson|document", "flexible schema|flexible|schemaless|different fields",
              "nested data and arrays|nested|embedded|array", "no joins by default|no joins|$lookup|collection"],
             "Can two documents in the same collection have different fields?"),
            ("MO-201", "mongo.model", 2, "When would you embed related data in a document, and when would you reference it?",
             ["embed when read together|embed|read together|one-to-few", "reference for large/many|reference|one-to-many|many-to-many|unbounded",
              "16 MB document limit|16 mb|16mb|document size|grows", "duplication vs consistency|duplicat|consisten|update"],
             "What happens if an embedded array grows without limit?"),
            ("MO-202", "mongo.query", 2, "What is an index in MongoDB, and how do you check whether a query uses one?",
             ["avoids a full scan|faster|avoid scanning|b-tree", "explain()|explain|executionstats",
              "COLLSCAN vs IXSCAN|collscan|ixscan|collection scan", "write and memory cost|write|slower writes|memory"],
             "What does explain() show for a query that has no index?"),
            ("MO-301", "mongo.query", 3, "How would you design a compound index for a query that filters by status and sorts by createdAt?",
             ["compound index|compound|{status: 1|multiple fields", "field order matters (ESR)|order matters|prefix|esr|equality, sort, range",
              "sort served by the index|sort|in-memory sort", "selectivity / covered query|selectiv|covered"],
             "Does the order of fields in a compound index matter? Why?"),
            ("MO-302", "mongo.agg", 3, "Explain the MongoDB aggregation pipeline with an example report it can produce.",
             ["stages in a pipeline|stage|pipeline", "$match early|$match|match", "$group|group",
              "$project/$sort/$lookup|$project|$sort|$lookup|$unwind"],
             "How would you get total sales per customer from an orders collection?"),
            ("MO-401", "mongo.ops", 4, "How do MongoDB transactions, write concern and read concern affect consistency?",
             ["multi-document transactions|transaction|session", "write concern majority|write concern|majority|w:",
              "read concern / stale reads|read concern|stale|snapshot", "replica set roles|replica|primary|secondary",
              "latency cost|latency|performance|cost"],
             "What can a reader see on a secondary that has not replicated a write yet?"),
            ("MO-402", "mongo.model", 4, "A collection has grown to 500 million documents and queries are slowing down. How do you approach it?",
             ["find slow queries|explain|profiler|slow query", "review indexes|index", "archive or TTL old data|archive|ttl|old data",
              "sharding|shard", "working set vs RAM|working set|ram|memory|projection"],
             "Do all queries need all the documents, or is most of the data old?"),
            ("MO-501", "mongo.ops", 5, "How would you choose a shard key for a multi-tenant SaaS application, and what can go wrong?",
             ["high cardinality|cardinality", "even distribution, no hot shard|hot shard|hotspot|monotonic|even",
              "targeted queries by tenant|tenant|targeted|query isolation", "compound or hashed key|compound|hashed",
              "hard to change later|resharding|hard to change"],
             "What happens if the shard key is a timestamp?"),
        ],
    },
    "web_fundamentals": {
        "name": "Web & HTTP fundamentals", "skills": ["REST API", "HTTP", "OAuth", "HTML", "CSS"],
        "topics": {"web.http": ("HTTP and REST", []),
                   "web.auth": ("Authentication and sessions", ["web.http"]),
                   "web.security": ("Web security", ["web.auth"]),
                   "web.perf": ("Caching and performance", ["web.http"])},
        "questions": [
            ("WE-101", "web.http", 1, "What are the main HTTP methods, and what is the difference between GET and POST?",
             ["GET reads|get retrieves|get reads|read|fetch", "POST creates/submits|post creates|submit|send data|create",
              "PUT/PATCH/DELETE|put|patch|delete", "body vs query, idempotency|body|query string|idempotent|safe"],
             "Which method would you use to load a page, and which to submit a form?"),
            ("WE-102", "web.http", 1, "What do HTTP status codes 200, 201, 400, 401, 403, 404 and 500 mean?",
             ["2xx success|ok|created|success", "400 bad request|bad request|client error", "401 vs 403|unauthori|forbidden",
              "404 not found|not found", "500 server error|server error|internal"],
             "Which range means the client made a mistake, and which means the server failed?"),
            ("WE-201", "web.http", 2, "What makes an API RESTful? How would you design endpoints for orders and their items?",
             ["resources as nouns|resource|noun|/orders", "HTTP verbs|method|verb", "stateless", "nested resources|/orders/|nested|sub-resource",
              "status codes / pagination|status code|pagination|filter"],
             "What URL and method would return the items of one order?"),
            ("WE-202", "web.auth", 2, "What is the difference between session-based and token-based authentication?",
             ["server-side session|session id|server stores|server-side", "self-contained token|token|jwt|self-contained",
              "cookie vs Authorization header|cookie|header|bearer", "scaling and revocation|scal|stateless|revocation|revoke"],
             "Where is the login state kept in each approach?"),
            ("WE-301", "web.security", 3, "What is CORS, why do browsers enforce it, and how do you configure it safely?",
             ["same-origin policy|same-origin|origin", "preflight OPTIONS|preflight|options",
              "Access-Control-Allow-* headers|access-control-allow|header", "allowlist, not *|allowlist|whitelist|not *|credentials"],
             "Why can a page on site A not freely read responses from site B?"),
            ("WE-302", "web.security", 3, "Explain XSS and CSRF, and how you prevent each.",
             ["XSS injects script|xss|inject|cross-site scripting", "escape/sanitize/CSP|escap|sanitiz|content security policy|csp",
              "CSRF forges a request|csrf|forged|cross-site request forgery", "CSRF token / SameSite|csrf token|samesite|same-site"],
             "Which attack runs attacker code in your page, and which tricks the browser into sending a request?"),
            ("WE-401", "web.perf", 4, "How would you design HTTP caching for an API and its static assets?",
             ["Cache-Control max-age|cache-control|max-age", "ETag / 304 revalidation|etag|last-modified|304|conditional",
              "CDN / edge|cdn|edge", "hashed asset names|cache busting|hash|immutable", "private / no-store for user data|private|no-store|personal"],
             "How does the browser know whether its cached copy is still valid?"),
            ("WE-402", "web.auth", 4, "How does OAuth 2.0 with OpenID Connect work for 'Sign in with Google', and what is PKCE for?",
             ["authorization code flow|authorization code|code flow", "redirect and consent|redirect|consent",
              "ID token vs access token|id token|access token|openid", "PKCE stops code interception|pkce|code verifier|code challenge|intercept"],
             "Why does the app receive a short-lived code first instead of a token?"),
        ],
    },
    "java_core": {
        "name": "Core Java & OOP", "skills": ["Java"],
        "topics": {"java.oop": ("OOP and language basics", []),
                   "java.collections": ("Collections and generics", ["java.oop"]),
                   "java.exceptions": ("Exceptions and resources", ["java.oop"]),
                   "java.jvm": ("JVM memory and garbage collection", ["java.collections"])},
        "questions": [
            ("JA-101", "java.oop", 1, "What are the four pillars of object-oriented programming? Give a Java example of one.",
             ["encapsulation|encapsulat|private", "inheritance|inherit|extends", "polymorphism|polymorph|overrid|overload",
              "abstraction|abstract|interface"],
             "Which pillar is about hiding fields behind methods?"),
            ("JA-102", "java.oop", 1, "What is the difference between an abstract class and an interface in Java?",
             ["many interfaces, one superclass|multiple interfaces|implement many|single inheritance|one class",
              "abstract classes hold state|state|fields|constructor", "default methods|default method|java 8",
              "contract vs is-a|contract|is-a|capabilit"],
             "How many abstract classes can a class extend, and how many interfaces can it implement?"),
            ("JA-201", "java.collections", 2, "When would you use an ArrayList, a LinkedList, a HashMap and a HashSet?",
             ["ArrayList: index access|arraylist|random access|index", "LinkedList: inserts/deque|linkedlist|insert|deque",
              "HashMap: lookup by key|hashmap|key-value|key", "HashSet: unique values|hashset|unique|no duplicates"],
             "Which one would you use to check quickly whether you have already seen an id?"),
            ("JA-202", "java.oop", 2, "Why must equals and hashCode be overridden together?",
             ["used by hash collections|hashmap|hashset|hash-based", "equal objects need equal hashes|same hash|contract|equal objects",
              "lookups fail otherwise|lookup|cannot find|duplicates", "based on the same fields|same fields|consistent"],
             "What happens if two equal objects land in different HashMap buckets?"),
            ("JA-203", "java.exceptions", 2,
             "What is the difference between checked and unchecked exceptions, and what does try-with-resources do?",
             ["checked must be handled|checked|must handle|throws|declare", "unchecked = RuntimeException|unchecked|runtimeexception",
              "try-with-resources closes|try-with-resources|autocloseable|close", "no resource leaks|leak|finally"],
             "Which kind does the compiler force you to handle?"),
            ("JA-301", "java.collections", 3, "How does HashMap work internally, and what changed in Java 8?",
             ["array of buckets by hash|bucket|hash|array", "collisions chain|collision|linked list|chain",
              "treeify to red-black tree|tree|red-black|treeif", "load factor and resize|load factor|resiz|rehash|0.75"],
             "Where does an entry go when two keys map to the same bucket?"),
            ("JA-302", "java.collections", 3, "Explain Java generics and type erasure. What does List<? extends Number> allow?",
             ["compile-time type safety|type safe|compile", "type erasure|erasure|erased", "upper-bounded wildcard|wildcard|upper bound|extends",
              "read, not add (PECS)|pecs|producer|cannot add|read"],
             "Can you add an Integer to a List<? extends Number>? Why not?"),
            ("JA-401", "java.jvm", 4, "How is JVM memory organized, and how would you investigate an OutOfMemoryError in production?",
             ["heap, stack, metaspace|heap|stack|metaspace", "generations and GC|young|old generation|gc|garbage",
              "heap dump|heap dump|heapdumponoutofmemoryerror|jmap", "analyse retained objects|mat|visualvm|analy|leak suspect",
              "GC logs / leak|gc log|leak|retained"],
             "What file would you capture to see which objects fill the heap?"),
            ("JA-402", "java.jvm", 4, "How do you choose and tune a garbage collector for a low-latency service?",
             ["G1 / ZGC / Shenandoah|g1|zgc|shenandoah", "pause time vs throughput|pause|latency|throughput",
              "heap sizing|heap size|xmx|xms", "measure with GC logs|gc log|measure|allocation rate"],
             "Is the goal short pauses or maximum throughput?"),
            ("JA-501", "java.oop", 5, "How would you design a Java library API so it can evolve for years without breaking its users?",
             ["small public surface|interface|minimal|public api|encapsulat", "semantic versioning and deprecation|semver|semantic version|deprecat",
              "immutable values / builders|immutab|builder|value object", "binary compatibility|binary compat|modules|jpms"],
             "What changes to a public class break code that was compiled against the old version?"),
        ],
    },
    "java_concurrency": {
        "name": "Java concurrency", "skills": ["Multithreading"],
        "topics": {"conc.threads": ("Threads and synchronization", ["java.oop"]),
                   "conc.executors": ("Executors and futures", ["conc.threads"]),
                   "conc.patterns": ("Concurrent structures and pitfalls", ["conc.threads"])},
        "questions": [
            ("JC-101", "conc.threads", 1, "What is the difference between a process and a thread?",
             ["process has its own memory|own memory|separate memory|address space", "threads share memory|share|same process",
              "threads are lighter|light|cheaper|context switch", "shared state needs care|shared state|communicat|synchron"],
             "Do two threads of the same program see the same variables?"),
            ("JC-201", "conc.threads", 2, "What does the synchronized keyword do, and what is a race condition?",
             ["race condition = lost update|race|interleav|lost update", "lock / monitor|lock|monitor|synchronized",
              "one thread at a time|one thread|mutual exclusion", "visibility / happens-before|visib|happens-before"],
             "What can go wrong if two threads run count++ at the same time?"),
            ("JC-202", "conc.executors", 2, "Why use an ExecutorService instead of creating threads directly?",
             ["thread pool reuse|pool|reuse", "submit tasks, get futures|submit|future|callable",
              "bounded resources|limit|bounded|resource", "lifecycle and shutdown|shutdown|lifecycle"],
             "What happens if a server creates a new thread for each of 10,000 requests?"),
            ("JC-301", "conc.patterns", 3, "What is a deadlock, and how do you prevent one?",
             ["circular wait|circular|each waits|wait for each other", "consistent lock order|lock order|ordering|same order",
              "tryLock with timeout|trylock|timeout", "detect with a thread dump|thread dump|jstack|detect"],
             "Thread A holds lock 1 and wants lock 2, while thread B does the opposite. What happens?"),
            ("JC-302", "conc.patterns", 3,
             "What does volatile guarantee, and how is ConcurrentHashMap different from a synchronized map?",
             ["visibility guarantee|visib|main memory|happens-before", "not atomic|not atomic|count++|atomic",
              "fine-grained locking / CAS|fine-grained|cas|segment|bucket", "single lock contention|single lock|contention|whole map"],
             "Does volatile make count++ safe?"),
            ("JC-401", "conc.executors", 4,
             "How would you call three remote services in parallel in Java and combine their results with a timeout?",
             ["CompletableFuture|completablefuture|supplyasync", "allOf / thenCombine|allof|thencombine|join",
              "timeouts|ortimeout|completeontimeout|timeout", "dedicated executor|executor|thread pool",
              "fallback on failure|exceptionally|handle|fallback"],
             "Which CompletableFuture method waits for several futures at once?"),
            ("JC-402", "conc.executors", 4, "What are virtual threads in Java 21, and when do they help?",
             ["lightweight, JVM-scheduled|lightweight|jvm|millions|cheap", "blocking I/O workloads|blocking|i/o|thread-per-request",
              "not for CPU-bound work|cpu", "pinning pitfalls|pinning|synchronized|thread local"],
             "Why can a server have far more virtual threads than platform threads?"),
        ],
    },
    "spring": {
        "name": "Spring Boot & JPA", "skills": ["Spring Boot", "Hibernate"],
        "topics": {"spring.di": ("Dependency injection and beans", ["java.oop"]),
                   "spring.web": ("REST controllers and validation", ["web.http"]),
                   "spring.data": ("JPA and transactions", ["sql.basics"]),
                   "spring.ops": ("Security and resilience", ["spring.di"])},
        "questions": [
            ("SP-101", "spring.di", 1, "What is dependency injection, and how does Spring provide it?",
             ["dependencies given, not created|inversion of control|ioc|provided|inject",
              "constructor injection|constructor|autowired", "beans in the container|bean|container|application context",
              "testability, loose coupling|test|mock|loose coupl"],
             "In a Spring app, who creates the objects your class needs?"),
            ("SP-102", "spring.web", 1, "What does @RestController do, and how do you map a GET request with a path variable?",
             ["@RestController = controller + body|restcontroller|responsebody", "@GetMapping|getmapping|requestmapping",
              "@PathVariable|pathvariable", "returns JSON|json|serializ"],
             "Which annotation reads the {id} part of /orders/{id}?"),
            ("SP-201", "spring.web", 2, "How do you validate request bodies and return consistent error responses in Spring Boot?",
             ["@Valid + constraints|@valid|valid|notnull|notblank|size", "@ControllerAdvice/@ExceptionHandler|controlleradvice|exceptionhandler",
              "400 with error body|400|error body|problem detail", "validation exception|methodargumentnotvalid|bindexception"],
             "Where can you handle an exception once for every controller?"),
            ("SP-202", "spring.di", 2, "What bean scopes does Spring support, and what is the default?",
             ["singleton is default|singleton", "prototype", "request / session|request|session",
              "singletons must be thread-safe|thread|stateless|shared"],
             "How many instances of a @Service class exist by default?"),
            ("SP-301", "spring.data", 3, "What does @Transactional do, and why does it sometimes not work?",
             ["proxy-based|proxy|aop", "self-invocation bypasses it|self-invocation|same class|internal call",
              "rollback rules|rollback|runtimeexception|checked", "propagation|propagation|requires_new|required",
              "public methods only|public"],
             "What happens when one method calls another @Transactional method in the same class?"),
            ("SP-302", "spring.data", 3, "What is the N+1 query problem in JPA/Hibernate, and how do you fix it?",
             ["1 query + N lazy loads|n+1|lazy", "JOIN FETCH / EntityGraph|join fetch|fetch join|entitygraph",
              "batch fetching|batch|batchsize", "detect in SQL logs|sql log|statistics|detect|log"],
             "How many SQL queries run when you load 100 orders and then touch each order's customer?"),
            ("SP-401", "spring.ops", 4, "How would you secure a Spring Boot REST API with JWT and role-based access?",
             ["Spring Security filter chain|spring security|securityfilterchain|filter chain|filter",
              "JWT resource server|jwt|resource server|oauth2", "roles / @PreAuthorize|role|preauthorize|authorit",
              "stateless sessions|stateless|csrf|session"],
             "Where in the request path is the token checked?"),
            ("SP-402", "spring.ops", 4,
             "How would you keep a Spring Boot microservice healthy when a downstream service is slow or failing?",
             ["timeouts|timeout", "retries with backoff|retr|backoff", "circuit breaker|circuit breaker|resilience4j",
              "bulkhead / fallback|bulkhead|fallback", "metrics and health|metric|actuator|observab|monitor"],
             "What happens to your threads if the downstream call never returns?"),
            ("SP-501", "spring.data", 5,
             "How would you keep data consistent across several Spring microservices without distributed transactions?",
             ["saga|saga|orchestrat|choreograph", "transactional outbox|outbox", "idempotent consumers|idempoten",
              "compensation / eventual consistency|compensat|eventual"],
             "If the payment succeeds but the stock update fails, how do you undo the payment?"),
        ],
    },
    "sql_databases": {
        "name": "SQL & relational databases", "skills": ["SQL"],
        "topics": {"sql.basics": ("Queries, joins and aggregation", []),
                   "sql.design": ("Schema design and normalization", ["sql.basics"]),
                   "sql.perf": ("Indexes and query plans", ["sql.basics"]),
                   "sql.tx": ("Transactions and isolation", ["sql.design"])},
        "questions": [
            ("SQ-101", "sql.basics", 1, "What is the difference between INNER JOIN and LEFT JOIN?",
             ["INNER keeps matches only|inner|only match|both tables", "LEFT keeps all left rows|left join|all rows|all left",
              "NULLs where no match|null", "example|customer|order|example"],
             "What happens to customers with no orders in each case?"),
            ("SQ-102", "sql.basics", 1, "What is the difference between WHERE and HAVING?",
             ["WHERE filters rows before grouping|where|before group|rows", "HAVING filters groups|having|after group|groups",
              "aggregates allowed in HAVING|aggregate|count|sum", "GROUP BY|group by"],
             "Can you use COUNT(*) in a WHERE clause?"),
            ("SQ-201", "sql.basics", 2, "How would you find the second-highest salary in each department?",
             ["window function|window|row_number|dense_rank|rank", "PARTITION BY department|partition by|partition",
              "ORDER BY salary DESC|order by|desc", "ties handled|ties|dense_rank|duplicate"],
             "Which window function numbers rows within each department?"),
            ("SQ-202", "sql.design", 2, "What is normalization? Explain first, second and third normal form briefly.",
             ["removes redundancy/anomalies|redundan|duplicat|anomal", "1NF atomic values|1nf|first normal|atomic",
              "2NF whole-key dependency|2nf|second normal|partial", "3NF no transitive dependency|3nf|third normal|transitive"],
             "Why is storing a customer's address on every order row a problem?"),
            ("SQ-301", "sql.perf", 3, "How do indexes speed up queries, and when can an index hurt?",
             ["B-tree seek|b-tree|btree|sorted|seek", "avoids a full scan|full scan|table scan|scan",
              "slower writes|write|insert|update", "low selectivity / unused|selectiv|small table|unused"],
             "What extra work does each INSERT do when a table has five indexes?"),
            ("SQ-302", "sql.perf", 3, "A query that took 50 ms now takes 8 seconds. How do you investigate it?",
             ["EXPLAIN ANALYZE|explain|query plan|execution plan", "missing index / scan|index|seq scan|full scan",
              "stale statistics|statistic|analyze|cardinality", "data growth / locks|growth|lock|parameter"],
             "Which command shows how the database actually ran the query?"),
            ("SQ-303", "sql.tx", 3, "What do the ACID properties mean?",
             ["atomicity: all or nothing|atomic|all or nothing", "consistency: constraints hold|consisten|constraint",
              "isolation: concurrent transactions|isolat|concurren", "durability: survives crashes|durab|crash|commit"],
             "What guarantees that a money transfer is never left half done?"),
            ("SQ-401", "sql.tx", 4, "Explain transaction isolation levels and the anomalies each one prevents.",
             ["read committed / dirty reads|read committed|dirty read", "repeatable read / non-repeatable|repeatable read|non-repeatable",
              "serializable / phantoms|serializable|phantom", "MVCC vs locking trade-off|mvcc|lock|trade-off|performance"],
             "What can one transaction see while another has not committed yet?"),
            ("SQ-402", "sql.design", 4,
             "How would you design orders, products and inventory tables so that stock is never oversold?",
             ["keys and constraints|foreign key|constraint|order_items", "one transaction|transaction|atomic",
              "row lock or optimistic version|for update|row lock|optimistic|version", "stock >= 0 check / reservation|check|>= 0|reserv"],
             "What happens if two customers buy the last item at the same moment?"),
            ("SQ-501", "sql.design", 5,
             "When would you move from one relational database to read replicas, partitioning or sharding, and what do you give up?",
             ["read replicas for reads (lag)|replica|replication lag|read scal", "partitioning by range|partition",
              "sharding for writes|shard", "lose cross-shard joins/transactions|cross-shard|join|complex"],
             "Which of these helps if writes, not reads, are the bottleneck?"),
        ],
    },
    "linux_scripting": {
        "name": "Linux & shell scripting", "skills": ["Linux", "Bash"],
        "topics": {"linux.basics": ("Files, processes and permissions", []),
                   "linux.net": ("Networking and troubleshooting", ["linux.basics"]),
                   "linux.scripting": ("Shell scripting and automation", ["linux.basics"])},
        "questions": [
            ("LI-101", "linux.basics", 1, "What do Linux permissions like rwxr-x--- mean, and how do you change them?",
             ["read/write/execute|read|write|execute|rwx", "owner/group/others|owner|group|other", "chmod (e.g. 750)|chmod|750|octal",
              "chown for ownership|chown|ownership"],
             "Which three groups of users do the three blocks refer to?"),
            ("LI-102", "linux.basics", 1, "How do you find the process using the most CPU or memory, and how do you stop it?",
             ["top / htop / ps|top|htop|ps", "find the PID|pid|process id", "kill (SIGTERM, then -9)|kill|sigterm|sigkill",
              "sort by %CPU/%MEM|sort|%cpu|%mem|cpu|memory"],
             "Which command shows a live list of processes?"),
            ("LI-201", "linux.net", 2, "A service on a server is not reachable on port 8080. Which commands would you use to check it?",
             ["is it listening (ss/netstat)|ss|netstat|lsof|listen", "test locally (curl/nc)|curl|telnet|nc",
              "firewall / security group|firewall|iptables|ufw|security group", "service logs/status|journalctl|systemctl|log"],
             "How would you check whether anything is listening on that port?"),
            ("LI-202", "linux.scripting", 2,
             "Outline a bash script that backs up a directory every day and deletes backups older than 7 days.",
             ["archive (tar/rsync)|tar|rsync|zip|archive", "timestamped name|date|timestamp", "find -mtime +7 -delete|find|mtime|-delete",
              "schedule with cron|cron|crontab|schedul", "fail on errors|set -e|exit code|error"],
             "Which command finds files older than seven days?"),
            ("LI-301", "linux.basics", 3, "A server's disk is 100% full. How do you find what uses the space and fix it safely?",
             ["df -h|df", "du / ncdu to find large dirs|du|ncdu|largest", "logs and rotation|log|logrotate|rotat",
              "deleted-but-open files|lsof|deleted|open file", "clean, archive or extend|clean|archive|extend|resize"],
             "Which command shows the size of each directory?"),
            ("LI-302", "linux.net", 3, "Explain what happens at the network level when you run curl https://example.com.",
             ["DNS resolution|dns|resolv", "TCP handshake|tcp|handshake|syn", "TLS handshake/certificate|tls|ssl|certificate",
              "HTTP request/response|http|get|request|response"],
             "What has to happen before any HTTP bytes can be sent?"),
            ("LI-401", "linux.net", 4,
             "A Linux server shows a high load average but low CPU usage. What could cause it, and how do you find out?",
             ["load = run queue incl. waiting|load average|run queue|queue", "I/O wait / D state|iowait|i/o wait|io wait|uninterruptible|d state",
              "iostat / vmstat / iotop|iostat|vmstat|iotop", "slow disk or NFS|disk|nfs|storage"],
             "Which processes count towards load even when they are not using the CPU?"),
        ],
    },
    "cicd": {
        "name": "CI/CD & Git", "skills": ["Git", "Jenkins", "GitHub Actions", "GitLab CI", "CI/CD"],
        "topics": {"ci.git": ("Git and branching", []),
                   "ci.pipeline": ("Build and test pipelines", ["ci.git"]),
                   "ci.deploy": ("Deployment strategies and releases", ["ci.pipeline"])},
        "questions": [
            ("CI-101", "ci.git", 1, "What is the difference between git merge and git rebase?",
             ["merge keeps history + merge commit|merge commit|preserve", "rebase rewrites to a linear history|rebase|linear|rewrite|replay",
              "don't rebase shared branches|shared|public|force push", "conflicts|conflict"],
             "Which one creates an extra commit, and which one rewrites commits?"),
            ("CI-102", "ci.pipeline", 1, "What is continuous integration, and what does a basic CI pipeline do?",
             ["integrate often|frequent|often|every commit|every push", "automated build|build", "automated tests|test",
              "fast feedback|feedback|fail fast|lint"],
             "What should happen automatically when someone opens a pull request?"),
            ("CI-201", "ci.pipeline", 2, "Describe the stages you would put in a pipeline for a containerised web service.",
             ["build|build|compile", "unit tests|test", "lint / security scan|lint|scan|sast|security",
              "build and push image|image|docker build|registry|push", "deploy with approval|deploy|staging|approval|production"],
             "What must be true before an image is pushed to the registry?"),
            ("CI-202", "ci.git", 2, "Compare trunk-based development with GitFlow.",
             ["trunk: short-lived branches|trunk|short-lived|main", "GitFlow: develop/release/hotfix|gitflow|develop|release branch|hotfix",
              "feature flags|feature flag|toggle", "release cadence / conflicts|cadence|continuous|conflict"],
             "How long do feature branches live in each model?"),
            ("CI-301", "ci.deploy", 3, "Compare rolling, blue-green and canary deployments.",
             ["rolling replaces gradually|rolling|gradual", "blue-green switches environments|blue-green|blue/green|switch",
              "canary sends a small share|canary|percentage|subset|small", "rollback speed, risk, cost|rollback|risk|cost"],
             "Which strategy sends 5% of traffic to the new version first?"),
            ("CI-302", "ci.pipeline", 3, "How do you manage secrets in a CI/CD pipeline?",
             ["never in the repo|not in code|never commit|repo|git", "secret store|vault|secrets manager|secret store|ci secret",
              "masked, least privilege|mask|least privilege|scop", "rotation / short-lived OIDC creds|rotat|short-lived|oidc"],
             "Where should a database password live if not in the repository?"),
            ("CI-401", "ci.deploy", 4, "How would you make database schema changes safe in a continuous deployment pipeline?",
             ["expand and contract|backward compatible|expand|contract", "versioned migrations|migration|flyway|liquibase",
              "old and new code run together|old and new|both versions|deploy order", "rollback plan / flags / backfill|rollback|feature flag|backfill"],
             "During a rolling deploy, old and new code run together. What must the schema support?"),
            ("CI-402", "ci.pipeline", 4, "Your pipeline takes 45 minutes. How would you speed it up?",
             ["parallel jobs / test splitting|parallel|split", "caching|cache", "build only what changed|incremental|affected|only changed|changed",
              "measure the slowest stage|measure|bottleneck|slowest", "fix flaky / select tests|flaky|test selection|select"],
             "Which stage takes longest, and can it run in parallel?"),
        ],
    },
    "containers": {
        "name": "Docker & containers", "skills": ["Docker"],
        "topics": {"ctr.basics": ("Images and containers", ["linux.basics"]),
                   "ctr.build": ("Dockerfiles and image builds", ["ctr.basics"]),
                   "ctr.runtime": ("Networking, storage and security", ["ctr.basics"])},
        "questions": [
            ("CO-101", "ctr.basics", 1, "What is the difference between a Docker image and a container?",
             ["image = read-only template|image|template|blueprint|read-only", "container = running instance|container|running|instance",
              "layers|layer", "run / pull from registry|docker run|registry|pull"],
             "Which of the two can you run many copies of?"),
            ("CO-102", "ctr.basics", 1, "How is a container different from a virtual machine?",
             ["shares the host kernel|kernel", "VM runs a full guest OS|hypervisor|guest os|full os|operating system",
              "lighter and faster to start|light|fast|smaller", "isolation via namespaces/cgroups|namespace|cgroup|isolat"],
             "Does a container boot its own operating-system kernel?"),
            ("CO-201", "ctr.build", 2, "How do you write a small, fast-building Dockerfile for a Node or Java app?",
             ["multi-stage build|multi-stage|multistage", "slim base image|alpine|slim|distroless|small base",
              "layer caching order|cache|copy package|order|layer", ".dockerignore|dockerignore", "non-root user|non-root|user"],
             "Why copy the dependency file before the source code?"),
            ("CO-202", "ctr.runtime", 2, "How do containers keep data that must survive a restart?",
             ["volumes|volume", "bind mounts|bind mount|mount", "container filesystem is ephemeral|ephemeral|lost|removed",
              "stateful services|database|stateful"],
             "What happens to files written inside a container when it is removed?"),
            ("CO-301", "ctr.runtime", 3, "How do containers on one host talk to each other, and how does port publishing work?",
             ["user-defined bridge network|bridge|network", "DNS by service name|dns|service name|container name|by name",
              "-p host:container|-p|publish|host port", "compose networks|compose"],
             "How can the api container reach the database container by name?"),
            ("CO-302", "ctr.basics", 3, "A container keeps restarting. How do you find out why?",
             ["docker logs|logs", "exit code / OOMKilled (137)|exit code|137|oom|inspect", "entrypoint / command errors|entrypoint|command|crash",
              "healthcheck and limits|healthcheck|health|memory limit|resource"],
             "What does exit code 137 usually mean?"),
            ("CO-401", "ctr.runtime", 4, "How would you harden container images and the container runtime for production?",
             ["run as non-root|non-root|root", "minimal image|distroless|minimal|fewer packages", "scan for CVEs|scan|trivy|cve|vulnerab",
              "read-only FS / drop capabilities|read-only|capabilit|seccomp", "signed images / SBOM / pinned|sign|sbom|pin"],
             "What can an attacker do inside a container that runs as root?"),
        ],
    },
    "kubernetes": {
        "name": "Kubernetes", "skills": ["Kubernetes", "Helm"],
        "topics": {"k8s.objects": ("Pods, Deployments and Services", ["ctr.basics"]),
                   "k8s.config": ("Configuration, probes and resources", ["k8s.objects"]),
                   "k8s.ops": ("Scaling, rollouts and troubleshooting", ["k8s.config"])},
        "questions": [
            ("KU-101", "k8s.objects", 1, "What are a Pod, a Deployment and a Service in Kubernetes?",
             ["Pod = smallest unit|pod|smallest|containers", "Deployment keeps desired replicas|deployment|replica|desired",
              "Service = stable address + load balancing|service|stable|load balanc", "labels and selectors|label|selector"],
             "Why do you need a Service if Pods already have IP addresses?"),
            ("KU-201", "k8s.config", 2, "How do you pass configuration and secrets to a Pod?",
             ["ConfigMap|configmap", "Secret|secret", "env vars or mounted files|env|environment|volume|mount|file",
              "not baked into the image|not in the image|image|external secret|base64"],
             "Should a password be baked into the container image?"),
            ("KU-202", "k8s.config", 2, "What is the difference between liveness, readiness and startup probes?",
             ["liveness restarts the container|liveness|restart", "readiness controls traffic|readiness|traffic|endpoint",
              "startup probe for slow starts|startup|slow start", "bad probes cause restart loops|misconfig|cascad|restart loop"],
             "Which probe stops traffic without restarting the Pod?"),
            ("KU-301", "k8s.ops", 3, "A Pod is in CrashLoopBackOff. How do you debug it?",
             ["kubectl describe / events|describe|event", "logs --previous|logs|--previous|previous",
              "exit code / OOMKilled / probes|exit code|oom|probe", "config, image, env, command|config|image|env|command"],
             "How do you see the logs of the container that has just crashed?"),
            ("KU-302", "k8s.config", 3, "What are resource requests and limits, and what happens when a container exceeds them?",
             ["requests drive scheduling|request|schedul", "limits cap usage|limit|cap|maximum", "CPU is throttled|throttl",
              "memory over limit is OOMKilled|oom|killed", "QoS classes|qos|guaranteed|burstable"],
             "What does the scheduler use to decide which node has room?"),
            ("KU-401", "k8s.ops", 4, "How does the Horizontal Pod Autoscaler work, and why might it fail to scale?",
             ["metric target (CPU/custom)|metric|cpu|custom", "relative to requests|request|percentage",
              "metrics-server needed|metrics-server|metrics api|metrics server", "min/max and stabilization|min|max|stabiliz|cooldown",
              "no node capacity (cluster autoscaler)|cluster autoscaler|pending|node|capacity"],
             "CPU utilization is a percentage of what?"),
            ("KU-402", "k8s.ops", 4, "How would you do a zero-downtime rolling update in Kubernetes?",
             ["maxSurge / maxUnavailable|maxsurge|maxunavailable|rolling", "readiness probe gates traffic|readiness",
              "graceful shutdown (preStop/SIGTERM)|prestop|sigterm|graceful|termination", "PodDisruptionBudget|poddisruptionbudget|pdb",
              "rollout undo|rollout undo|rollback|undo"],
             "What tells Kubernetes that a new Pod is ready to receive traffic?"),
            ("KU-501", "k8s.ops", 5, "How would you design multi-tenant Kubernetes clusters for several teams?",
             ["namespaces|namespace", "RBAC|rbac|role", "quotas and limit ranges|quota|limitrange|limit range",
              "network policies|network polic", "policy engine / separate clusters|opa|kyverno|policy|separate cluster|blast radius"],
             "How do you stop one team's workload from using the whole cluster?"),
        ],
    },
    "cloud_iac": {
        "name": "Cloud & infrastructure as code", "skills": ["AWS", "Azure", "GCP", "Terraform", "Ansible"],
        "topics": {"cloud.core": ("Compute, storage and networking", []),
                   "cloud.iam": ("Identity and access", ["cloud.core"]),
                   "cloud.iac": ("Infrastructure as code", ["cloud.core"])},
        "questions": [
            ("CL-101", "cloud.core", 1, "What are EC2, S3 and RDS in AWS, or their equivalents on another cloud?",
             ["EC2 = virtual machines|ec2|virtual machine|compute", "S3 = object storage|s3|object storage|bucket|files",
              "RDS = managed relational DB|rds|managed database|relational", "managed, pay-as-you-go|managed|pay"],
             "Where would you store uploaded images, and where would the application run?"),
            ("CL-201", "cloud.core", 2,
             "Explain a VPC with public and private subnets. Where would you put a web server and a database?",
             ["VPC / CIDR|vpc|cidr|virtual network", "public subnet + internet gateway|public subnet|internet gateway",
              "database in a private subnet|private subnet|private", "NAT, route tables, security groups|nat|route table|security group"],
             "Should the database be reachable from the internet?"),
            ("CL-202", "cloud.iac", 2, "What is infrastructure as code, and why use Terraform?",
             ["declarative code in version control|declarative|code|version control|git", "repeatable environments|repeat|reproduc|consistent",
              "plan then apply|plan|apply", "state, providers, review|state|provider|review"],
             "How would you recreate an environment exactly after someone deleted it?"),
            ("CL-301", "cloud.iam", 3, "How do IAM roles differ from IAM users, and what is least privilege?",
             ["roles give temporary credentials|role|temporary|assume|sts", "users have long-term keys|user|long-term|access key",
              "least privilege|least privilege|minimum", "policies / instance profiles|polic|instance profile|service account"],
             "How should an EC2 instance get permission to read S3 without storing keys?"),
            ("CL-302", "cloud.iac", 3, "What is Terraform state, and how do teams share it safely?",
             ["state maps code to real resources|state|tfstate|real resources|map", "remote backend|remote|backend|s3|terraform cloud",
              "state locking|lock|dynamodb", "secrets in state, encrypt|secret|sensitive|encrypt"],
             "What happens if two people run terraform apply at the same time?"),
            ("CL-401", "cloud.iac", 4, "How would you structure Terraform for dev, staging and production across several teams?",
             ["reusable modules|module", "separate state per environment|separate state|per environment|workspace",
              "variables per environment|variable|tfvars", "plan/apply in CI with review|ci|pull request|review|pipeline",
              "drift and policy checks|drift|policy|sentinel|opa"],
             "Should production and dev share one state file?"),
            ("CL-402", "cloud.core", 4, "How would you design a web application on AWS to survive the loss of an availability zone?",
             ["multiple AZs|multi-az|availability zone|multiple az", "load balancer|load balancer|alb|elb",
              "auto scaling group|auto scaling|autoscal", "database failover|multi-az|replica|failover", "stateless app, S3, backups|stateless|s3|backup"],
             "Where do the instances run if one data centre goes down?"),
            ("CL-501", "cloud.core", 5, "How would you cut a cloud bill that grew 40% in three months without hurting reliability?",
             ["cost visibility by tag/team|tag|cost explorer|visibility|allocation", "rightsizing / idle resources|rightsiz|idle|unused",
              "reserved / savings plans / spot|reserved|savings plan|spot", "storage and data transfer|storage|lifecycle|data transfer|egress",
              "budgets, alerts, ownership|budget|alert|owner|finops"],
             "How would you first find out which team or service the cost belongs to?"),
        ],
    },
    "observability": {
        "name": "Monitoring & reliability", "skills": ["Prometheus", "Grafana", "ELK", "Monitoring"],
        "topics": {"obs.signals": ("Metrics, logs and traces", []),
                   "obs.slo": ("SLIs, SLOs and alerting", ["obs.signals"]),
                   "obs.incident": ("Incident response", ["obs.slo"])},
        "questions": [
            ("OB-101", "obs.signals", 1, "What is the difference between metrics, logs and traces?",
             ["metrics = numbers over time|metric|number|counter|aggregat", "logs = event records|log|event|record",
              "traces = request path|trace|span|request path|distributed", "used together|together|when to use|correlat"],
             "Which one shows the path of one request through five services?"),
            ("OB-201", "obs.signals", 2, "Which metrics would you monitor for a web API?",
             ["latency percentiles|latency|response time|p95|p99", "error rate|error|5xx", "traffic|traffic|requests per second|throughput|rps",
              "saturation|saturation|cpu|memory|golden signal"],
             "How would you know that users are getting errors or slow pages?"),
            ("OB-301", "obs.slo", 3, "What are SLIs, SLOs and error budgets, and how do they guide releases?",
             ["SLI = measured indicator|sli|indicator|measure", "SLO = target|slo|target|99.9", "error budget|error budget|budget",
              "budget spent -> slow releases|freeze|slow down|spent|exhaust"],
             "With a 99.9% SLO, how much downtime is allowed in a month?"),
            ("OB-302", "obs.signals", 3, "How would you set up centralized logging for 30 microservices?",
             ["structured JSON logs|structured|json", "correlation / trace IDs|correlation|trace id|request id",
              "collector agent|collector|fluent|agent|shipper", "store and retention|elk|elastic|loki|retention|index"],
             "How would you find all the log lines that belong to one user request?"),
            ("OB-401", "obs.slo", 4, "How do you design alerts that wake people only for real problems?",
             ["alert on symptoms / user impact|symptom|user impact|user-facing", "SLO burn-rate alerts|burn rate|burn-rate",
              "actionable with a runbook|runbook|actionable", "reduce noise: dedupe, severity, routing|noise|dedup|severity|routing"],
             "Should a CPU spike at 3 a.m. with no user impact page someone?"),
            ("OB-402", "obs.incident", 4, "Walk me through how you would run a production incident from detection to postmortem.",
             ["detect and triage|detect|alert|triage", "roles and communication|incident commander|role|communicat|status",
              "mitigate first (rollback)|mitigat|rollback|restore", "blameless postmortem, actions|postmortem|blameless|root cause|action item"],
             "Is the first goal to find the root cause or to restore service?"),
        ],
    },
    "python_data": {
        "name": "Python & pandas", "skills": ["Python", "pandas", "NumPy"],
        "topics": {"py.basics": ("Python data structures", []),
                   "py.pandas": ("pandas data wrangling", ["py.basics"]),
                   "py.quality": ("Data cleaning and performance", ["py.pandas"])},
        "questions": [
            ("PY-101", "py.basics", 1, "What is the difference between a list, a tuple, a set and a dictionary in Python?",
             ["list: ordered, mutable|list|mutable", "tuple: immutable|tuple|immutable", "set: unique values|set|unique|duplicate",
              "dict: key-value|dict|key"],
             "Which one would you use to remove duplicate ids?"),
            ("PY-102", "py.pandas", 1, "What is a pandas DataFrame, and how do you select the rows that meet a condition?",
             ["table of rows and columns|table|rows and columns|tabular", "boolean mask|boolean|mask|df[df",
              "loc / query|loc|query", "columns are Series|series|column"],
             "How would you keep only the rows where sales are above 100?"),
            ("PY-201", "py.pandas", 2, "How do you handle missing values in a dataset with pandas?",
             ["find them (isna)|isna|isnull|count", "drop rows/columns|dropna|drop", "impute (fillna)|fillna|impute|median|mean",
              "ask why they are missing|why|bias|flag|reason"],
             "Before filling a missing value, what should you find out about why it is missing?"),
            ("PY-202", "py.pandas", 2, "Explain groupby in pandas with an example, and how it compares with SQL GROUP BY.",
             ["split-apply-combine|split|apply|combine", "aggregations (agg/sum/mean)|agg|sum|mean|count",
              "same idea as SQL GROUP BY|sql|group by", "multiple aggregations / reset_index|reset_index|multiple|named"],
             "How would you compute the average order value per city?"),
            ("PY-301", "py.pandas", 3,
             "What is the difference between merge, join and concat in pandas, and what can go wrong when merging?",
             ["merge = SQL-style join on keys|merge|key|sql", "concat stacks frames|concat|stack|append",
              "how= inner/left/outer|inner|left|outer|how=", "duplicate keys multiply rows|duplicate|explo|many-to-many|validate"],
             "What happens to the row count if a key is duplicated on both sides?"),
            ("PY-302", "py.quality", 3, "Why is vectorized pandas or NumPy code faster than looping over rows, and when is it not possible?",
             ["runs in C on arrays|vectori|c |numpy|array", "row loops are slow (iterrows/apply)|iterrows|loop|apply|slow",
              "whole-column operations|broadcast|whole column|column", "complex logic: np.where / numba|np.where|numba|complex"],
             "What happens in Python on each iteration of iterrows()?"),
            ("PY-401", "py.quality", 4, "A pandas job runs out of memory on a 20 GB CSV. What would you do?",
             ["read in chunks|chunk", "smaller dtypes / category|dtype|category|downcast", "load only needed columns|usecols|only the columns|needed columns",
              "columnar / out-of-core tools|parquet|polars|dask|duckdb|spark", "push work into a database|database|sql|push down"],
             "Do you need every column, and are the data types as small as they could be?"),
        ],
    },
    "statistics": {
        "name": "Statistics & experimentation", "skills": ["Statistics", "A/B Testing"],
        "topics": {"stats.desc": ("Descriptive statistics", []),
                   "stats.inference": ("Hypothesis testing", ["stats.desc"]),
                   "stats.experiments": ("Experiments and causality", ["stats.inference"])},
        "questions": [
            ("ST-101", "stats.desc", 1, "When would you report the median instead of the mean?",
             ["skewed data / outliers|skew|outlier", "median is robust|median|robust|middle", "examples: income, prices|income|salar|price|long tail",
              "mean is pulled by extremes|mean|sensitive|pulled|affected"],
             "What happens to the average salary if one CEO joins the dataset?"),
            ("ST-201", "stats.inference", 2, "What does a p-value mean, and what does it not mean?",
             ["P(data this extreme | H0)|probability|this extreme|if the null|assuming", "not P(H0 is true)|not the probability|does not mean|not mean",
              "alpha threshold|0.05|alpha|significance level", "effect size matters|effect size|practical"],
             "Is a p-value the probability that the null hypothesis is true?"),
            ("ST-202", "stats.desc", 2, "What is the difference between correlation and causation? Give an example.",
             ["correlation = move together|correlat|together|associat", "causation = one causes the other|caus",
              "confounders|confound|third variable|lurking", "experiments establish cause|experiment|randomi"],
             "Ice-cream sales and drownings rise together. Does one cause the other?"),
            ("ST-301", "stats.experiments", 3, "How would you design an A/B test for a new checkout button?",
             ["hypothesis and metric|hypothes|metric|conversion", "random assignment|random", "sample size / power / MDE|sample size|power|minimum detectable|mde",
              "fixed duration, no peeking|duration|peek|week|significan"],
             "How do you decide how many users each variant needs?"),
            ("ST-302", "stats.inference", 3, "What are Type I and Type II errors, and how does sample size affect them?",
             ["Type I = false positive|type i|false positive", "Type II = false negative|type ii|false negative",
              "power = 1 - beta|power|beta", "bigger samples raise power|larger sample|more data|sample size|bigger"],
             "Which error means you launched a change that did nothing?"),
            ("ST-401", "stats.experiments", 4,
             "Your A/B test showed a significant lift, but the business metric did not move after launch. What could explain it?",
             ["novelty effect|novelty|short-term", "peeking / multiple testing|peek|multiple|false positive",
              "sample ratio mismatch / bucketing bug|sample ratio|srm|bucket|bug", "population or season differs|segment|population|season",
              "winner's curse|winner|regression to the mean|overestimat"],
             "Did the test population look like the full user base?"),
            ("ST-402", "stats.experiments", 4, "How would you estimate the effect of a change when you cannot run a randomized experiment?",
             ["difference-in-differences|difference-in-difference|diff-in-diff|diff in diff", "regression with controls|regression|control|covariate",
              "matching / propensity|matching|propensity", "natural experiments / synthetic control|instrument|natural experiment|synthetic control",
              "state the assumptions|assum|parallel trend"],
             "Is there a comparable group that did not get the change?"),
        ],
    },
    "bi_visualization": {
        "name": "BI & data visualization", "skills": ["Power BI", "Tableau", "Excel", "Data Visualization"],
        "topics": {"bi.charts": ("Chart choice and dashboard design", []),
                   "bi.metrics": ("KPIs and metric definitions", ["bi.charts"]),
                   "bi.model": ("BI data models", ["sql.design"])},
        "questions": [
            ("BI-101", "bi.charts", 1, "Which chart would you use for sales over time, sales by region, and the share of each product?",
             ["line chart for time|line", "bar chart for categories|bar", "share: stacked bar, pie only if few|stacked|pie|share|100%",
              "avoid clutter / 3D|3d|clutter|simple"],
             "Which chart type shows a trend best?"),
            ("BI-201", "bi.metrics", 2, "What makes a good KPI? Give an example for an online store.",
             ["tied to a goal|goal|objective|aligned", "precise definition|defin|formula|measurable", "actionable, owned|action|owner",
              "example: conversion, AOV, retention|conversion|average order|retention|repeat"],
             "Could two teams calculate your KPI differently?"),
            ("BI-202", "bi.charts", 2, "How would you design a dashboard for store managers who have two minutes each morning?",
             ["know the audience and decision|audience|user|decision|question", "few key metrics up top|few|key metric|summary|top",
              "comparisons to target/last period|target|previous|compar|last week", "exceptions, drill-down|drill|filter|exception|alert"],
             "What decision should a manager be able to make after looking at it?"),
            ("BI-301", "bi.model", 3, "What is a star schema, and why do BI tools such as Power BI prefer it?",
             ["fact table of measures|fact", "dimension tables of attributes|dimension", "one-to-many relationships on keys|relationship|key|one-to-many",
              "simpler and faster filtering|simpl|fast|filter|aggregat"],
             "Where would you store the sale amounts, and where the product names?"),
            ("BI-302", "bi.metrics", 3, "Two dashboards show different revenue for the same month. How would you resolve it?",
             ["compare definitions (gross/net/refunds)|defin|gross|net|refund", "filters, time zone, date field|filter|time zone|timezone|date",
              "source and refresh time|source|refresh|fresh", "one certified source / semantic layer|single source|certified|semantic layer"],
             "Do both dashboards define revenue, and the month, in the same way?"),
            ("BI-401", "bi.model", 4,
             "How would you set up a governed self-service BI layer so teams can build reports without metric drift?",
             ["semantic / metrics layer|semantic|metrics layer|certified|dbt", "shared definitions + catalog|definition|dictionary|catalog",
              "row-level security|row-level|security|access", "ownership, review, versioning|owner|review|version"],
             "Where should the official definition of 'active customer' live?"),
        ],
    },
    "system_design": {
        "name": "System design", "skills": ["System Design", "Microservices", "Kafka", "Redis"],
        "topics": {"sd.scale": ("Scalability and load balancing", []),
                   "sd.data": ("Storage, caching and consistency", ["sd.scale"]),
                   "sd.async": ("Queues and asynchronous processing", ["sd.scale"]),
                   "sd.reliability": ("Availability and resilience", ["sd.async"])},
        "questions": [
            ("SD-301", "sd.scale", 3,
             "What is the difference between vertical and horizontal scaling, and what must be true of an app to scale horizontally?",
             ["vertical = bigger machine|vertical|bigger|scale up", "horizontal = more machines|horizontal|more machines|scale out",
              "stateless / shared sessions|stateless|session", "load balancer|load balanc"],
             "Where does the user's session live if requests reach different servers?"),
            ("SD-302", "sd.data", 3, "Where would you add a cache in a web application, and how do you keep it from serving stale data?",
             ["cache-aside with Redis/Memcached|cache-aside|redis|memcached|read-through", "TTL / expiry|ttl|expir",
              "invalidate on write|invalidat|write-through|evict", "hit rate / hot keys|hit rate|hot key"],
             "What happens to the cached product price when the price changes?"),
            ("SD-401", "sd.async", 4, "When would you put a message queue between two services, and what delivery guarantees should you expect?",
             ["decouple and absorb spikes|decouple|buffer|spike|async", "at-least-once delivery|at-least-once|at least once|exactly once",
              "idempotent consumers|idempoten|dedup", "retries and dead-letter queue|dead-letter|dead letter|retry|order"],
             "What happens if the consumer crashes after processing a message but before acknowledging it?"),
            ("SD-402", "sd.data", 4, "Explain the CAP theorem and how it affects the choice of database.",
             ["consistency, availability, partition tolerance|consisten|availab|partition", "partitions force a choice|choose|partition happen|trade",
              "CP vs AP / eventual consistency|cp|ap|eventual", "examples of databases|cassandra|dynamo|postgres|mongo|example"],
             "During a network split, can a database both answer every request and stay consistent?"),
            ("SD-501", "sd.reliability", 5, "How would you design a service for 99.99% availability?",
             ["redundancy, no single point of failure|redundan|single point", "multi-AZ/region failover|multi-az|multi-region|region|failover",
              "health checks + load balancing|health check|load balanc", "graceful degradation, timeouts, breakers|degrad|circuit|timeout",
              "~52 min/yr error budget|52 min|4 min|error budget"],
             "How many minutes of downtime per year does 99.99% allow?"),
            ("SD-502", "sd.data", 5, "How would you design a URL shortener that handles 10,000 writes and 1 million reads per second?",
             ["ID generation (base62/counter)|base62|counter|hash|id generation", "key-value store, partitioned|key-value|nosql|partition",
              "heavy caching / CDN for reads|cache|cdn|read-heavy", "uniqueness / collisions|collision|unique",
              "async analytics, expiry|analytics|async|expir"],
             "Is the system read-heavy or write-heavy, and what does that suggest?"),
        ],
    },
}

# Scenario problem: (sid, roles, domains, level, kind, title, situation, [(stage prompt, key points)], hint)
SCENARIOS = [
    ("SC-MERN-2", ["mern_fullstack"], ["react", "node_express", "mongodb"], 2, "implementation", "Sign-up flow",
     "You are building a sign-up form in React that posts to an Express endpoint and stores the user in MongoDB.",
     [("How would you structure the React form state and validation?",
       ["controlled inputs / form library|controlled|usestate|form library|react hook form", "client validation|validat|required|email",
        "loading and error feedback|loading|disable|error message"]),
      ("What should the Express endpoint do before it saves the user?",
       ["server-side validation|server-side|validat", "hash the password|hash|bcrypt|argon", "unique email (index, 409)|unique|duplicate|409",
        "correct status codes|201|400|status"])],
     "Start with the data the form collects and what could be wrong with it."),
    ("SC-MERN-3", ["mern_fullstack"], ["node_express", "mongodb", "react"], 3, "troubleshooting", "Slow product list",
     "After a release, the product list page of your MERN app takes 4 seconds to load instead of 300 ms.",
     [("What would you check first, and what data would you collect?",
       ["find the slow request (devtools/APM)|devtools|network|apm|which request", "server timings and logs|log|response time|timing",
        "what changed in the release|release|change|diff|deploy"]),
      ("The API runs a MongoDB query that scans the whole products collection. How do you fix and verify it?",
       ["confirm with explain()|explain|collscan", "add the right index|index", "paginate / project fields|paginat|limit|projection",
        "measure before and after|measure|before and after|compare"]),
      ("How would you stop this kind of regression reaching production again?",
       ["performance tests / budgets|performance test|load test|budget", "slow-query alerts|slow query|profiler|alert",
        "p95 latency monitoring|p95|monitor|dashboard"])],
     "Is the time spent in the browser, the network, the API or the database?"),
    ("SC-MERN-4", ["mern_fullstack"], ["node_express", "react", "system_design"], 4, "design", "Live order status",
     "Customers should see their order move from 'packed' to 'shipped' to 'delivered' without refreshing the page.",
     [("Which mechanism would you use to push updates to the browser, and why?",
       ["WebSocket or SSE|websocket|socket.io|server-sent|sse", "vs polling trade-off|polling|long polling", "connection count / scale|connection|scale"]),
      ("How does an update reach the right client when several Node instances run?",
       ["pub/sub between instances|pub/sub|pubsub|redis|broker", "per-user/order channels|room|channel|user", "adapter / sticky sessions|adapter|sticky"]),
      ("How do you handle a client that disconnects and reconnects?",
       ["resync current state|resync|current state|fetch", "last event id / sequence|last event|sequence|id", "reconnect with backoff|backoff|retry|reconnect"])],
     "Who knows that the status changed, and how does the browser find out?"),
    ("SC-MERN-5", ["mern_fullstack"], ["system_design", "node_express", "mongodb"], 5, "system_design", "Flash sale",
     "Design a flash sale: 50,000 users try to buy 1,000 discounted items in the first minute.",
     [("Clarify: which requirements and numbers matter most?",
       ["never oversell|oversell|inventory|accura", "peak traffic numbers|peak|requests per second|traffic|rps",
        "fairness and user experience|fair|latency|experience"]),
      ("Sketch the architecture.",
       ["CDN / static caching|cdn|static|cache", "queue or waiting room|queue|waiting room|throttl",
        "atomic stock counter|atomic|decr|reservation|redis", "async order processing|async|worker|separate"]),
      ("How do you guarantee that item 1,001 is never sold?",
       ["atomic decrement / single writer|atomic|single writer|lua|transaction", "reservations expire|reserv|expir|timeout",
        "idempotent checkout|idempoten|duplicate|double"]),
      ("What fails first under load, and how do you degrade gracefully?",
       ["identify the bottleneck|bottleneck|hot key|database", "rate limit / shed load|rate limit|backpressure|shed",
        "monitoring and a kill switch|monitor|alert|kill switch|feature flag"])],
     "Separate the read traffic (viewing the sale) from the write traffic (buying)."),
    ("SC-JAVA-2", ["java_backend"], ["spring", "java_core", "sql_databases"], 2, "implementation", "Create-order endpoint",
     "Build a REST endpoint POST /orders in Spring Boot that saves an order with its items.",
     [("Which classes would you create, and how do they interact?",
       ["controller|controller", "service|service", "repository (JPA)|repository|jpa", "DTOs vs entities|dto|entity|mapping"]),
      ("How do you validate input and handle a product that does not exist?",
       ["@Valid + constraints|valid|annotation|notnull", "custom exception -> 404/400|exception|404|400",
        "@ControllerAdvice error body|controlleradvice|exceptionhandler|error response", "@Transactional save|transactional|transaction"])],
     "Follow the request from the HTTP call to the database row."),
    ("SC-JAVA-3", ["java_backend"], ["java_concurrency", "spring", "java_core"], 3, "troubleshooting", "Exhausted thread pool",
     "A Spring Boot service's p99 latency rose from 200 ms to 3 s, and its request thread pool is often exhausted.",
     [("How do you find where the time goes?",
       ["thread dump|thread dump|jstack", "APM / tracing / metrics|apm|trac|metric", "slow SQL / N+1|sql|n+1|query|log"]),
      ("Most threads wait on HTTP calls to a slow downstream service. What do you change?",
       ["connect/read timeouts|timeout", "circuit breaker|circuit breaker|resilience4j", "bulkhead / separate pool|bulkhead|separate pool|pool",
        "async / non-blocking client|async|non-blocking|reactive|webclient"]),
      ("How do you confirm the fix and protect against a repeat?",
       ["load test before/after|load test|before and after|compare", "alerts on p99 and saturation|alert|p99|saturation", "SLO dashboard|slo|dashboard"])],
     "What are the blocked threads waiting for?"),
    ("SC-JAVA-4", ["java_backend"], ["spring", "sql_databases", "system_design"], 4, "design", "Idempotent payments",
     "Design an idempotent payment-capture API: clients may retry the same request after a timeout.",
     [("How do you make retries safe?",
       ["idempotency key|idempotency key|request id|key", "store the result / dedupe table|store|dedup|table", "return the same response|same response|replay"]),
      ("Two identical requests arrive at the same moment. What happens?",
       ["unique constraint or lock|unique|lock|constraint", "race handled|race|concurren", "in-progress status|pending|in progress|status"]),
      ("How long do you keep idempotency records, and what about the payment provider?",
       ["TTL / retention|ttl|expir|retention", "pass the key downstream|provider|downstream|pass", "reconciliation / audit|reconcil|audit"])],
     "How does the server recognise that it has seen this exact request before?"),
    ("SC-JAVA-5", ["java_backend"], ["system_design", "spring", "sql_databases"], 5, "system_design", "Order management backend",
     "Design an order-management backend for 2,000 orders per second across inventory, payment and shipping services.",
     [("Clarify the requirements and constraints.",
       ["throughput and peaks|throughput|peak|2,000|2000", "consistency: no double charge|consisten|double|charge",
        "latency and availability targets|latency|availab"]),
      ("Describe the services and how they communicate.",
       ["service boundaries|service|bounded context", "events via a broker|event|kafka|broker|queue", "API gateway / sync queries|gateway|sync|rest"]),
      ("How do you keep order, payment and stock consistent?",
       ["saga|saga|orchestrat|choreograph", "outbox|outbox", "compensating actions|compensat|refund|release", "idempotent handlers|idempoten"]),
      ("How do you scale and observe it?",
       ["partition by order id|partition|shard|horizontal", "database per service / replicas|database per service|replica",
        "tracing and metrics|trac|correlation|metric|observab"])],
     "Which steps must succeed together, and which can happen later?"),
    ("SC-DEVOPS-2", ["devops_engineer"], ["containers", "linux_scripting"], 2, "implementation", "Containerise an app",
     "Containerise a small Python web app and run it with its PostgreSQL database on one machine.",
     [("What would your Dockerfile look like?",
       ["slim base image|slim|alpine|base image", "copy requirements first (cache)|requirements|cache|layer", "non-root user, CMD|non-root|user|cmd|expose"]),
      ("How do you run the app and the database together and keep the data?",
       ["docker compose|compose", "named volume|volume", "network / service names|network|service name|hostname", "env vars and secrets|env|secret|variable"])],
     "What does the image need to contain, and in which order should it be built?"),
    ("SC-DEVOPS-3", ["devops_engineer"], ["kubernetes", "cicd", "observability"], 3, "troubleshooting", "502s after a deploy",
     "After a deploy, 30% of requests to a Kubernetes service return 502 errors.",
     [("What do you check first?",
       ["the recent rollout|rollout|recent|change|deploy", "pod status and restarts|get pods|restart|status", "logs, events, describe|log|event|describe"]),
      ("Pods restart because the liveness probe fails while the app warms up. How do you fix it?",
       ["startup probe / initial delay|startup probe|initialdelay|initial delay", "separate readiness from liveness|readiness",
        "probe endpoint and timeouts|endpoint|timeout|threshold"]),
      ("How do you keep bad rollouts away from most users next time?",
       ["canary / progressive delivery|canary|progressive|argo rollouts", "automatic rollback on health|automat|rollback|health",
        "maxUnavailable / PDB|maxunavailable|pdb|disruption"])],
     "Which part of the system changed just before the errors started?"),
    ("SC-DEVOPS-4", ["devops_engineer"], ["cicd", "kubernetes", "cloud_iac"], 4, "design", "Monorepo pipeline",
     "Design CI/CD for 15 microservices in a monorepo that deploys to staging and production on Kubernetes.",
     [("How do you build and test only what changed?",
       ["detect affected services|affected|path filter|changed", "caching and parallel jobs|cache|parallel", "immutable tags (commit SHA)|sha|tag|immutable"]),
      ("How do you promote a release from staging to production?",
       ["same artifact promoted|same image|same artifact|promot|immutable", "GitOps (Argo CD/Flux)|gitops|argo|flux",
        "gates: tests, approvals|approval|gate|test"]),
      ("How do you handle secrets, rollbacks and audit?",
       ["secret manager / external secrets|secret|vault|sealed", "rollback to previous version|rollback|revert|previous", "audit trail|audit|who|history"])],
     "Which services need to be rebuilt when one folder changes?"),
    ("SC-DEVOPS-5", ["devops_engineer"], ["system_design", "kubernetes", "cloud_iac", "observability"], 5, "system_design",
     "Two-region platform",
     "Design the platform for a 40-service product that must run in two regions with zero-downtime deploys "
     "and a 30-minute recovery-time objective.",
     [("Clarify the requirements.",
       ["RTO / RPO|rto|rpo|recovery", "active-active or active-passive|active-active|active-passive|active", "traffic, data residency, budget|traffic|residency|budget|cost"]),
      ("Describe the infrastructure layout.",
       ["multi-AZ in each region|multi-az|availability zone|region", "a cluster per region|cluster", "global load balancing / DNS failover|global|dns|failover|load balanc",
        "Terraform modules|terraform|iac|module"]),
      ("How do data and failover work?",
       ["cross-region replication|replicat|cross-region", "failover runbook / automation|runbook|automat|failover", "backups with restore tests|backup|restore"]),
      ("How do you operate and verify it?",
       ["SLO monitoring and alerting|slo|monitor|alert", "DR drills / chaos tests|drill|game day|chaos|test", "capacity and cost|capacity|cost"])],
     "Start from the recovery objective: what must already be running in the second region?"),
    ("SC-DA-2", ["data_analyst"], ["sql_databases", "bi_visualization"], 2, "implementation", "Monthly revenue report",
     "The sales team asks for monthly revenue by region for the last 12 months from an orders table.",
     [("Write or describe the SQL you would use.",
       ["GROUP BY month and region|group by|month|region", "SUM of revenue|sum|revenue", "date filter for 12 months|where|12 months|date|interval",
        "join to regions|join|region"]),
      ("How do you check the numbers before you share them?",
       ["reconcile with finance totals|reconcil|total|finance", "nulls, duplicates, refunds|null|duplicate|refund", "spot-check rows|spot|sample|check"])],
     "Which columns do you group by, and which do you add up?"),
    ("SC-DA-3", ["data_analyst"], ["statistics", "sql_databases", "bi_visualization"], 3, "troubleshooting", "Falling active users",
     "Weekly active users dropped 15% last week on the dashboard. The product manager wants to know why by tomorrow.",
     [("How do you check whether the drop is real or a data issue?",
       ["pipeline / tracking health|pipeline|tracking|data quality|missing", "logging or release changes|logging|release|change", "compare with raw events|raw|source|compare"]),
      ("It is real. How do you find where it comes from?",
       ["segment by platform/country/channel|segment|platform|country|channel", "new vs returning cohorts|cohort|new|returning", "funnel step|funnel|step"]),
      ("How do you present the finding?",
       ["headline first|summary|headline|first", "evidence chart|chart|evidence", "recommendation and confidence|recommend|next step|confidence"])],
     "Before explaining the drop, how would you prove that it really happened?"),
    ("SC-DA-4", ["data_analyst"], ["statistics", "python_data"], 4, "design", "Pricing-page experiment",
     "Plan the analysis of an A/B test for a new pricing page, with revenue per visitor as the main metric.",
     [("Which metrics and guardrails would you define?",
       ["primary metric: revenue per visitor|revenue per visitor|primary", "guardrails: refunds, conversion, churn|guardrail|refund|conversion|churn",
        "randomization unit|unit|visitor|user"]),
      ("How do you size and run the test?",
       ["power / sample size / MDE|power|sample size|mde|minimum detectable", "skewed revenue: outliers, CUPED|skew|outlier|cuped|variance",
        "full weeks|week|duration"]),
      ("How do you analyse it and decide?",
       ["confidence interval|confidence interval|interval|significan", "SRM check|sample ratio|srm", "pre-registered segments|segment|pre-regist|heterogen"])],
     "Revenue per visitor is very skewed. What does that do to the variance?"),
    ("SC-DA-5", ["data_analyst"], ["bi_visualization", "sql_databases", "python_data"], 5, "system_design", "Company metric layer",
     "Design the analytics stack and metric layer for a company where five teams build their own dashboards "
     "and the numbers often disagree.",
     [("Clarify the problems and requirements.",
       ["inconsistent definitions, low trust|definition|inconsisten|trust", "freshness needs|fresh|latency|real-time|daily",
        "self-service users|self-service|users|teams"]),
      ("Describe the architecture from source data to dashboards.",
       ["ingestion into a warehouse|ingest|warehouse|elt|etl", "modelled transformations (dbt)|dbt|transform|model",
        "semantic / metrics layer|semantic|metrics layer", "BI tool on top|bi|dashboard|power bi|tableau"]),
      ("How do you govern metrics and data quality?",
       ["owners and data contracts|owner|contract", "tests and freshness alerts|test|freshness|alert", "certified, documented|certif|document|catalog"]),
      ("How do you roll it out and measure success?",
       ["phased migration|phase|migrat|top dashboards", "adoption|adoption|usage", "fewer discrepancies / trust|discrepanc|trust|survey"])],
     "Where do the five teams' definitions of the same metric come apart?"),
    ("SC-FE-2", ["frontend_react"], ["react", "js_core"], 2, "implementation", "Searchable product list",
     "Build a searchable product list in React that calls /api/products?q=...",
     [("How do you structure the components and state?",
       ["controlled search input|input|controlled", "list component via props|list|props|component", "loading / error / empty states|loading|error|empty"]),
      ("How do you avoid a request on every keystroke and handle out-of-order responses?",
       ["debounce|debounce", "abort the previous request|abort|cancel|abortcontroller", "ignore stale responses|stale|latest|ignore|react query"])],
     "What should happen between the user typing and the request being sent?"),
    ("SC-FE-3", ["frontend_react"], ["react", "js_core"], 3, "troubleshooting", "Laggy form",
     "Users report that typing in a large form in your React app feels laggy.",
     [("How do you find the cause?",
       ["React Profiler|profiler|devtools", "count re-renders|re-render|render count|why did you render", "browser performance panel|performance|long task"]),
      ("The whole form re-renders on every keystroke. How do you fix it?",
       ["colocate state / split components|coloca|split|smaller", "memoization|memo|usememo|usecallback", "uncontrolled inputs / form library|uncontrolled|react hook form|form library"]),
      ("How do you keep it from regressing?",
       ["performance budget / test|budget|test", "lint rules and review|lint|review", "monitor INP / web vitals|inp|web vitals|monitor"])],
     "Which components render when one input changes?"),
    ("SC-FE-4", ["frontend_react"], ["react", "web_fundamentals"], 4, "design", "Live data grid",
     "Design the frontend for a dashboard that shows 10,000 live-updating rows.",
     [("How do you render that many rows efficiently?",
       ["virtualization / windowing|virtual|window|react-window", "pagination|paginat", "memoized rows|memo"]),
      ("How do live updates reach the table without freezing the UI?",
       ["WebSocket / SSE|websocket|sse|server-sent", "batch or throttle updates|batch|throttl", "normalized state by id|normaliz|by id|map"]),
      ("How do you keep it accessible and testable?",
       ["keyboard and ARIA|keyboard|aria|screen reader", "component and e2e tests|test|e2e", "error boundaries|error boundar|fallback"])],
     "How many of the 10,000 rows can the user actually see at once?"),
    ("SC-FE-5", ["frontend_react"], ["react", "web_fundamentals", "js_core"], 5, "system_design", "E-commerce frontend platform",
     "Design the frontend architecture for a large e-commerce site built by six teams, with strict performance targets.",
     [("Clarify the requirements.",
       ["Core Web Vitals targets|web vitals|lcp|performance target", "SEO|seo", "team autonomy and release cadence|team|autonom|release"]),
      ("Describe the rendering and delivery strategy.",
       ["SSR / SSG / ISR|ssr|ssg|isr|server render|next.js", "CDN / edge caching|cdn|edge", "code splitting / islands|split|island|lazy"]),
      ("How do six teams share code and still ship independently?",
       ["design system|design system|component library", "micro-frontends or monorepo|micro-frontend|module federation|monorepo",
        "contracts, versions, owners|contract|version|owner"]),
      ("How do you monitor and protect performance?",
       ["real-user monitoring|rum|real user|web vitals", "budgets in CI|budget|lighthouse|ci", "flags and rollback|feature flag|flag|rollback|a/b"])],
     "Which pages must be fast for search engines and first-time visitors?"),
]

# Experience-based templates by band: (tid, band, text with {skill}, key points, deepen probe)
EXPERIENCE_TEMPLATES = [
    ("EXP-J1", "junior", "Tell me about a project where you used {skill}. Which part did you build yourself, and what "
     "was the hardest problem you solved?",
     ["own contribution|i built|i wrote|i implemented|my part", "technical detail|component|api|function|query|module",
      "a concrete problem|problem|challenge|bug|issue", "outcome / learning|learn|result|outcome"],
     "If you rebuilt that part today, what would you change, and why?"),
    ("EXP-J2", "junior", "Describe a bug or error you hit while working with {skill}. How did you find the cause and fix it?",
     ["the symptom|error|symptom|crash|wrong", "how you investigated|debug|log|breakpoint|console|reproduc", "the root cause|cause|because|root",
      "the fix and a test|fix|test|verify"],
     "How did you make sure the same bug did not come back?"),
    ("EXP-J3", "junior", "How do you learn a new part of {skill} when you are stuck? Give a recent example.",
     ["official docs|documentation|docs|official", "small experiments|experiment|try|prototype|example", "asking / review|ask|mentor|review|forum",
      "a recent example|recent|last|example"],
     "What did you understand only after trying it yourself?"),
    ("EXP-M1", "mid", "Walk me through a feature you owned in production that used {skill}: the requirement, your "
     "design, and how you tested and released it.",
     ["the requirement|requirement|problem|user", "design and alternatives|design|approach|alternative|option", "testing|test",
      "release and monitoring|release|rollout|deploy|monitor"],
     "Which alternative design did you reject, and what would have gone wrong with it?"),
    ("EXP-M2", "mid", "Tell me about a production issue involving {skill} that you diagnosed. What did the evidence "
     "show, and what did you change so it did not happen again?",
     ["impact|impact|users|customer|outage", "evidence: logs, metrics|log|metric|trace|evidence|dashboard", "root cause|root cause|cause",
      "prevention|prevent|alert|test|fix|postmortem"],
     "What was the first wrong theory you had, and what disproved it?"),
    ("EXP-M3", "mid", "Tell me about a code review or design discussion where you disagreed about a {skill} approach. "
     "How was it resolved?",
     ["the options|option|approach|proposal", "trade-offs and reasoning|trade-off|because|pros|cons", "how it was resolved|resolv|agree|data|prototype",
      "outcome|outcome|result|in the end"],
     "Looking back, was the decision right? What evidence tells you?"),
    ("EXP-S1", "senior", "Describe an architecture decision you made involving {skill}. What options did you consider, "
     "what trade-offs decided it, and how did it turn out?",
     ["options considered|option|alternative", "decision criteria / trade-offs|trade-off|criteria|cost|latency|risk",
      "rationale|decid|chose|because", "outcome measured|outcome|measur|result|hindsight"],
     "What would have to change for the other option to become the better choice?"),
    ("EXP-S2", "senior", "Tell me about a time you led a significant technical change across a team, such as a migration "
     "or a new standard. How did you plan it and measure success?",
     ["plan and risks|plan|phase|risk", "bringing people along|team|stakeholder|buy-in|people", "execution / rollout|rollout|migrat|execut",
      "success metric|metric|measur|success"],
     "What would you do differently in the first month if you ran it again?"),
    ("EXP-S3", "senior", "What is the hardest scaling or reliability problem you have handled with {skill}, and what "
     "would you do differently now?",
     ["scale numbers|request|users|load|throughput|scale", "diagnosis|diagnos|found|profil|metric", "solution design|solution|design|redesign|cache|queue",
      "reflection|differently|lesson|learn"],
     "Which number told you the problem was solved?"),
]
INTRO_TEMPLATE = ("INTRO-1", "Thanks for joining. To start, please give me a short overview of your experience with {stack}: "
                  "the technologies you use most and the kind of systems you have worked on.")
WRAP_TEMPLATE = ("WRAP-1", "That is the end of my technical questions. Do you have any questions for me about the role, "
                 "the team or the next steps?")


# ---------------------------------------------------------------------------
# 4) Question hierarchy model
# ---------------------------------------------------------------------------
@dataclass
class Question:
    qid: str
    qtype: str                  # intro | experience | conceptual | scenario | wrap
    level: int
    text: str
    key_points: tuple = ()
    probe: str = ""
    domain: str = None          # conceptual question: its domain and topic
    topic: str = None
    band: str = None            # experience template: its band
    roles: tuple = ()           # scenario: roles and the domains it touches
    domains: tuple = ()
    kind: str = ""
    title: str = ""
    stages: tuple = ()          # scenario: ((prompt, key points), ...)


def kp_label(kp):
    return kp.split("|")[0]


def item_minutes(qtype, level, stages=1):
    m = CONFIG["minutes"]
    if qtype == "intro":
        return m["intro"]
    if qtype == "wrap":
        return m["wrap"]
    if qtype == "experience":
        return m["experience"]
    if qtype == "conceptual":
        return m["conceptual_base"] + m["per_level"] * level
    return stages * (m["stage_base"] + m["per_level"] * level)      # scenario stages


class QuestionHierarchy:
    """Role -> skill domain -> topic -> question -> probe / key points. Builds the indexes the
    selector needs and checks that the bank can serve every role at every level it may reach."""

    def __init__(self, domains=None, scenarios=None, templates=None, roles=None):
        self.domains = domains or DOMAINS
        self.roles = roles or ROLES
        self.questions = {}
        self.by_cell = {}           # (domain, level) -> [Question]  (conceptual)
        self.topics = {}            # topic -> (domain, name, prerequisites)
        for d, spec in self.domains.items():
            for t, (name, pre) in spec["topics"].items():
                self.topics[t] = (d, name, list(pre))
            for qid, topic, level, text, kps, probe in spec["questions"]:
                q = Question(qid, "conceptual", level, text, tuple(kps), probe, domain=d, topic=topic)
                self._add(q)
                self.by_cell.setdefault((d, level), []).append(q)
        self.scenarios = {}         # (role, level) -> [Question]
        for sid, roles_, doms, level, kind, title, text, stages, hint in (scenarios or SCENARIOS):
            stg = tuple((p, tuple(k)) for p, k in stages)
            q = Question(sid, "scenario", level, text, tuple(k for _, ks in stg for k in ks), hint,
                         roles=tuple(roles_), domains=tuple(doms), kind=kind, title=title, stages=stg)
            self._add(q)
            for r in roles_:
                self.scenarios.setdefault((r, level), []).append(q)
        self.experience = {}        # band -> [Question]
        for tid, band, text, kps, probe in (templates or EXPERIENCE_TEMPLATES):
            q = Question(tid, "experience", BANDS[band]["bar"], text, tuple(kps), probe, band=band)
            self._add(q)
            self.experience.setdefault(band, []).append(q)
        self.intro = Question(INTRO_TEMPLATE[0], "intro", 0, INTRO_TEMPLATE[1])
        self.wrap = Question(WRAP_TEMPLATE[0], "wrap", 0, WRAP_TEMPLATE[1])
        self._add(self.intro)
        self._add(self.wrap)

    def _add(self, q):
        if q.qid in self.questions:
            raise ValueError(f"duplicate question id {q.qid}")
        self.questions[q.qid] = q

    def prerequisites(self, topic):
        return self.topics.get(topic, (None, None, []))[2]

    def domain_levels(self, domain):
        return sorted({L for (d, L) in self.by_cell if d == domain})

    def coverage(self):
        """Conceptual questions per (domain, level): the bank-depth matrix."""
        return {d: {str(L): len(self.by_cell.get((d, L), [])) for L in range(1, 6)} for d in self.domains}

    def validate(self):
        issues = []
        for q in self.questions.values():
            if q.qtype in ("conceptual", "scenario", "experience"):
                if not 1 <= q.level <= 5:
                    issues.append(f"{q.qid}: level {q.level} outside 1-5")
                if q.qtype != "scenario" and not 2 <= len(q.key_points) <= 6:
                    issues.append(f"{q.qid}: {len(q.key_points)} key points (expected 2-6)")
                if not q.probe:
                    issues.append(f"{q.qid}: no probe")
            if q.qtype == "conceptual" and q.topic not in self.topics:
                issues.append(f"{q.qid}: unknown topic {q.topic}")
            if q.qtype == "conceptual" and self.topics.get(q.topic, (None,))[0] != q.domain:
                issues.append(f"{q.qid}: topic {q.topic} belongs to another domain")
        for t, (_, _, pre) in self.topics.items():
            for p in pre:
                if p not in self.topics:
                    issues.append(f"topic {t}: unknown prerequisite {p}")
        issues += [f"prerequisite cycle through {t}" for t in self._cycles()]
        for rid, role in self.roles.items():
            for d in role["weights"]:
                if d not in self.domains:
                    issues.append(f"{rid}: unknown domain {d}")
            for bid, band in BANDS.items():
                lo, hi = band["window"][0], min(5, band["window"][1] + 1)
                doms = list(role["weights"]) + ([role["design_domain"]] if band["design_shift"] and role["design_domain"] else [])
                for d in doms:
                    have = self.domain_levels(d)
                    for L in range(lo, hi + 1):
                        if not have or min(abs(L - x) for x in have) > 1:
                            issues.append(f"{rid}/{bid}: {d} has nothing within one level of L{L}")
            for L in range(2, 6):
                if not self.scenarios.get((rid, L)):
                    issues.append(f"{rid}: no scenario at L{L}")
        for band in BANDS:
            if len(self.experience.get(band, [])) < BANDS[band]["quota"]["EXPERIENCE"]:
                issues.append(f"{band}: fewer experience templates than the quota")
        return issues

    def _cycles(self):
        state, bad = {}, []

        def visit(t):
            state[t] = 1
            for p in self.prerequisites(t):
                if state.get(p) == 1:
                    bad.append(t)
                elif p in self.topics and not state.get(p):
                    visit(p)
            state[t] = 2
        for t in self.topics:
            if not state.get(t):
                visit(t)
        return bad

    def stats(self):
        n = {"conceptual": 0, "scenario": 0, "experience": 0}
        for q in self.questions.values():
            if q.qtype in n:
                n[q.qtype] += 1
        by_level = {str(L): sum(len(v) for (d, lv), v in self.by_cell.items() if lv == L) for L in range(1, 6)}
        return {"domains": len(self.domains), "topics": len(self.topics), "roles": len(self.roles),
                "questions": n, "scenario_stages": sum(len(q.stages) for q in self.questions.values()),
                "conceptual_by_level": by_level,
                "key_points": sum(len(q.key_points) for q in self.questions.values())}

    def tree(self, role_id):
        """The hierarchy as seen from one role: role -> domains -> topics -> question ids."""
        role = self.roles[role_id]
        out = {"role": role_id, "title": role["title"], "domains": []}
        for d, w in sorted(role["weights"].items(), key=lambda kv: -kv[1]):
            topics = []
            for t, (dom, name, pre) in self.topics.items():
                if dom != d:
                    continue
                qs = [q for q in self.questions.values() if q.topic == t]
                topics.append({"topic": t, "name": name, "prerequisites": pre,
                               "questions": [{"qid": q.qid, "level": q.level} for q in sorted(qs, key=lambda q: q.level)]})
            out["domains"].append({"domain": d, "name": self.domains[d]["name"], "weight": w, "topics": topics})
        out["scenarios"] = [{"qid": q.qid, "level": L, "title": q.title, "stages": len(q.stages)}
                            for (r, L), qs in sorted(self.scenarios.items()) if r == role_id for q in qs]
        return out

    def export(self):
        doms = {}
        for d, spec in self.domains.items():
            doms[d] = {"name": spec["name"], "skills": spec["skills"],
                       "topics": {t: {"name": n, "prerequisites": p} for t, (n, p) in spec["topics"].items()},
                       "questions": [{"qid": q[0], "topic": q[1], "level": q[2], "text": q[3],
                                      "key_points": [kp_label(k) for k in q[4]], "match_terms": q[4], "probe": q[5]}
                                     for q in spec["questions"]]}
        scen = [{"qid": q.qid, "title": q.title, "kind": q.kind, "level": q.level, "roles": list(q.roles),
                 "domains": list(q.domains), "situation": q.text, "hint": q.probe,
                 "stages": [{"prompt": p, "key_points": [kp_label(k) for k in ks], "match_terms": list(ks)}
                            for p, ks in q.stages]}
                for q in self.questions.values() if q.qtype == "scenario"]
        exp = [{"qid": q.qid, "band": q.band, "level": q.level, "text": q.text,
                "key_points": [kp_label(k) for k in q.key_points], "match_terms": list(q.key_points), "deepen_probe": q.probe}
               for q in self.questions.values() if q.qtype == "experience"]
        return {"levels": ["role", "skill domain", "topic", "question (type x level)", "probe and key points"],
                "domains": doms, "scenarios": scen, "experience_templates": exp,
                "intro": {"qid": self.intro.qid, "text": self.intro.text}, "wrap": {"qid": self.wrap.qid, "text": self.wrap.text}}


def _rank(seed, qid):
    return hashlib.sha256(f"{seed}|{qid}".encode()).hexdigest()


def _level_order(level, lo=1, hi=5):
    """Exact level first, then one below, one above, two below ... (a fallback below the target is safer)."""
    out = [level]
    for k in range(1, 5):
        out += [level - k, level + k]
    return [L for L in out if lo <= L <= hi]


def select_conceptual(h, domain, level, asked, seed, prefer_topics=()):
    """Next conceptual question for (domain, level): unasked, prerequisite topics first after a weak
    answer, nearest level if the cell is empty, rotated per session (exposure control)."""
    for L in _level_order(level):
        pool = [q for q in h.by_cell.get((domain, L), []) if q.qid not in asked]
        preferred = [q for q in pool if q.topic in prefer_topics]
        pool = preferred or pool
        if pool:
            return min(pool, key=lambda q: _rank(seed, q.qid)), L
    return None, None


def select_scenario(h, role, level, asked, seed):
    for L in _level_order(level, 2, 5):
        pool = [q for q in h.scenarios.get((role, L), []) if q.qid not in asked]
        if pool:
            return min(pool, key=lambda q: _rank(seed, q.qid)), L
    return None, None


# ---------------------------------------------------------------------------
# 5) Earlier-day assets: Day 9 skill dictionary, Day 10 experience parser, Day 45 handover
# ---------------------------------------------------------------------------
class SetupError(RuntimeError):
    pass


def find_project(root=None):
    here = os.path.dirname(os.path.abspath(__file__))
    for c in [root, here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), os.getcwd()]:
        if c and os.path.isdir(os.path.join(c, "parsers")) and os.path.isdir(os.path.join(c, "data")):
            return c
    return None


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def file_sha(path, n=16):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:n]


class Sources:
    """Loads the earlier-day assets by path. Every one is optional; the JSON records which were used."""

    def __init__(self, root=None):
        self.root = find_project(root)
        self.day9 = self.day10 = self.day45 = None
        self.status = {}
        for key, rel, kind in (("day9", DAY9_FILE, "py"), ("day10", DAY10_FILE, "py"), ("day45", DAY45_FILE, "json")):
            path = os.path.join(self.root, *rel) if self.root else None
            if not path or not os.path.isfile(path):
                self.status[key] = {"file": "/".join(rel), "used": False, "fallback": "built-in equivalent"}
                continue
            try:
                if kind == "py":
                    setattr(self, key, _load_module(f"zecpath_{key}", path))
                else:
                    with open(path, encoding="utf-8") as f:
                        self.day45 = json.load(f)
                self.status[key] = {"file": "/".join(rel), "used": True, "sha256_16": file_sha(path)}
            except Exception as exc:          # a broken earlier file must not stop the design build
                self.status[key] = {"file": "/".join(rel), "used": False, "error": repr(exc)[:160]}
        self.index, self.stacks = self._skill_index()
        self.skill_domain = {s: d for d, spec in DOMAINS.items() for s in spec["skills"]}

    def _skill_index(self):
        canonical = {}
        if self.day9:
            for name, meta in self.day9.CANONICAL_SKILLS.items():
                canonical[name] = list(meta.get("synonyms", []))
            stacks = {k.lower(): list(v) for k, v in self.day9.SKILL_STACKS.items()}
        else:
            canonical.update({k: list(v) for k, v in FALLBACK_SKILLS.items()})
            stacks = {k.lower(): list(v) for k, v in FALLBACK_STACKS.items()}
        for name, syns in EXTRA_SKILLS.items():
            canonical.setdefault(name, [])
            canonical[name] += syns
        index = {}
        for name, syns in canonical.items():
            for alias in [name] + syns:
                index.setdefault(alias.lower(), name)
        return index, stacks


_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#./-]*[a-z0-9+#]|[a-z0-9]")


def extract_skills(text, sources):
    """Canonical skills named in free text: longest alias match first, stacks expanded (Day 9)."""
    toks = _TOKEN.findall(text.lower())
    found, i = [], 0
    while i < len(toks):
        for n in (3, 2, 1):
            phrase = " ".join(toks[i:i + n])
            if len(toks[i:i + n]) < n:
                continue
            if phrase in sources.stacks:
                found += sources.stacks[phrase]
                i += n
                break
            if phrase in sources.index:
                found.append(sources.index[phrase])
                i += n
                break
        else:
            i += 1
    out = []
    for s in found:
        if s not in out:
            out.append(s)
    return out


STOP_TITLE = {"senior", "junior", "lead", "sr", "jr", "principal", "staff", "i", "ii", "iii", "associate", "trainee", "the"}


def _title_tokens(text):
    return {t for t in _TOKEN.findall(text.lower()) if t not in STOP_TITLE}


def title_score(title, aliases):
    t = " ".join(_TOKEN.findall(title.lower()))
    best = 0.0
    for a in aliases:
        if re.search(r"(^|\s)" + re.escape(a) + r"($|\s)", t):
            return 1.0
        A, T = _title_tokens(a), _title_tokens(title)
        if A and T:
            best = max(best, len(A & T) / len(A | T))
    return round(best, 3)


def resolve_role(title, jd_text, sources):
    """Map a requisition (title + JD text) to a role template and the domain weights for its plan."""
    cw = CONFIG["weights"]
    skills = extract_skills(f"{title}, {jd_text}", sources)
    evidence = {}
    for s in skills:
        d = sources.skill_domain.get(s)
        if d:
            evidence.setdefault(d, []).append(s)
    scores = []
    for rid, role in ROLES.items():
        ts = title_score(title, role["aliases"] + [role["title"]])
        ss = sum(w for d, w in role["weights"].items() if d in evidence)
        scores.append((round(cw["title"] * ts + cw["skills"] * ss, 3), ss, rid, ts))
    scores.sort(key=lambda s: (-s[0], -s[1], s[2]))
    ranked = [{"role": rid, "score": sc, "title_match": ts, "skill_coverage": round(ss, 3)} for sc, ss, rid, ts in scores]
    if scores[0][0] <= 0:                    # nothing in the title or JD matches any role template
        return {"title": title, "role": None, "role_title": None,
                "confidence": "none - no title or skill match; a recruiter chooses the role",
                "scores": ranked, "skills": skills, "domain_evidence": evidence, "weights": {},
                "added_domains": [], "unused_skills": [s for s in skills if s not in sources.skill_domain]}
    best = scores[0][2]
    template = ROLES[best]["weights"]
    total = sum(len(v) for v in evidence.values()) or 1
    share = {d: len(v) / total for d, v in evidence.items()}
    blended = {d: cw["template"] * template.get(d, 0.0) + cw["jd_evidence"] * share.get(d, 0.0)
               for d in set(template) | set(share)}
    kept = {d: w for d, w in blended.items() if w >= cw["min_domain"] or d in template}
    z = sum(kept.values())
    weights = {d: round(w / z, 3) for d, w in sorted(kept.items(), key=lambda kv: (-kv[1], kv[0]))}
    margin = scores[0][0] - (scores[1][0] if len(scores) > 1 else 0.0)
    return {"title": title, "role": best, "role_title": ROLES[best]["title"],
            "confidence": "high" if margin >= 0.15 else "medium" if margin >= 0.05 else "low - a recruiter confirms",
            "scores": ranked, "skills": skills, "domain_evidence": evidence, "weights": weights,
            "added_domains": sorted(d for d in weights if d not in template),
            "unused_skills": [s for s in skills if s not in sources.skill_domain]}


# ---------------------------------------------------------------------------
# 6) Experience-based logic
# ---------------------------------------------------------------------------
def experience_band(years):
    """0-2 yrs -> basics, 3-5 -> intermediate, 5+ -> advanced / system design. The brief's ranges
    leave 2-3 open and overlap at 5: years are role-relevant and continuous, so [0,3) is junior,
    [3,5) mid and 5.0 or more senior. Within 0.5 yr of the next band the window gets a stretch level."""
    if years is None or years < 0:
        raise ValueError("relevant years must be >= 0")
    lo_edge, hi_edge = CONFIG["band_edges"]
    band = "junior" if years < lo_edge else "mid" if years < hi_edge else "senior"
    nxt = {"junior": lo_edge, "mid": hi_edge}.get(band)
    boundary = nxt is not None and nxt - years <= CONFIG["boundary_years"]
    lo, hi = BANDS[band]["window"]
    hi = min(5, hi + 1) if boundary else hi
    why = (f"{years:.2f} relevant yrs -> {BANDS[band]['name']} ({BANDS[band]['brief']}); levels L{lo}-L{hi}, "
           f"start L{BANDS[band]['bar']}" + (f"; within {CONFIG['boundary_years']} yr of the next band: "
                                            f"stretch to L{hi}" if boundary else ""))
    return {"band": band, "boundary": boundary, "window": [lo, hi], "start": BANDS[band]["bar"], "why": why}


TECH_WORDS = ("engineer", "developer", "programmer", "architect", "administrator", "analyst", "devops", "sre",
              "tester", "qa", "data", "software", "web", "admin", "scientist")
GENERIC_TITLES = ("software engineer", "software developer", "developer", "programmer", "sde", "engineer",
                  "member of technical staff", "consultant", "technical lead", "tech lead")


def title_relevance(job_title, role_id, candidate_skills, sources):
    """Weight of one past job for the target role: same family 1.0, generic engineering title with
    the role's core skills on the resume 1.0, other technical 0.5, non-technical 0; interns x0.5."""
    r = CONFIG["relevance"]
    role = ROLES[role_id]
    t = job_title.lower()
    core = {s for d in role["weights"] for s in DOMAINS[d]["skills"]}
    title_skills = {s for s in extract_skills(job_title, sources) if s in core}
    if title_score(job_title, role["aliases"] + [role["title"]]) >= 0.5 or title_skills:
        w, why = r["same_family"], "same job family"
    elif any(re.search(r"(^|\s)" + re.escape(g) + r"($|\s)", " ".join(_TOKEN.findall(t))) for g in GENERIC_TITLES) \
            and len(core & set(candidate_skills)) >= r["core_skills_needed"]:
        w, why = r["generic_with_core_skills"], "generic title; resume lists the role's core skills"
    elif any(re.search(r"\b" + re.escape(k) + r"\b", t) for k in TECH_WORDS):
        w, why = r["technical_other"], "technical, other family"
    else:
        w, why = r["non_technical"], "not technical"
    if re.search(r"\b(intern|internship|trainee|apprentice)\b", t):
        w, why = w * r["intern_factor"], why + "; internship x0.5"
    return w, why


# Built-in copy of the Day 10 role-line parser (ROLE_LINE and _parse_month_year), used when the Day 10 file is
# missing. Titles and companies may hold digits and . ' ( ) / & + # ("Sr. Data Engineer", "C++ Developer",
# "McDonald's"); only real month names are dates ("Summer 2019" and "Janitor 2020" are not).
FALLBACK_MONTHS = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                               "nov", "dec"), 1)}
FALLBACK_MONTH_NAME = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
                       r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
FALLBACK_ROLE_LINE = re.compile(
    r"(?P<title>[^\W\d_][\w .'\u2019()/&+#-]{0,99}),\s*(?P<company>[^\W_][\w .'\u2019()/&+#!-]{0,99})\s*\|\s*"
    r"(?P<start>" + FALLBACK_MONTH_NAME + r"\s+\d{4})\s*-\s*(?P<end>" + FALLBACK_MONTH_NAME + r"\s+\d{4}|Present)\b",
    re.IGNORECASE)


def _parse_month_year(text):
    """First day of the month written as 'Jan 2020', 'January 2020' or 'Sept 2020' (ValueError otherwise)."""
    parts = text.split()
    if len(parts) != 2 or not re.fullmatch(FALLBACK_MONTH_NAME, parts[0], re.IGNORECASE) \
            or not re.fullmatch(r"\d{4}", parts[1]):
        raise ValueError(f"not a month and year: {text!r}")
    return date(int(parts[1]), FALLBACK_MONTHS[parts[0][:3].lower()], 1)      # year 0000 raises ValueError as well


def _parse_roles_fallback(text):
    """(title, company, start, end) of each role line; a match that is not a real month and year is skipped."""
    jobs = []
    for m in FALLBACK_ROLE_LINE.finditer(text or ""):
        try:
            start = _parse_month_year(m.group("start"))
            end = None if m.group("end").lower() == "present" else _parse_month_year(m.group("end"))
        except ValueError:                   # e.g. year 0000: not a date, so not a role
            continue
        jobs.append((m.group("title").strip(), m.group("company").strip(), start, end))
    return jobs


def effective_experience(resume_text, role_id, sources, candidate_skills=None):
    """Role-relevant years from the resume's job lines (Day 10 parser). Each month counts once, at
    the highest weight of the jobs held that month, so overlapping jobs are not double counted.
    Months are whole and both end months count, as in Day 10: "Jan 2020 - May 2022" is 29 months and
    a December end followed by a January start leaves no gap. 'Present' is the AS_OF month; months
    after AS_OF do not count, so a role that starts later (or ends before it starts) adds nothing."""
    skills = candidate_skills if candidate_skills is not None else extract_skills(resume_text, sources)
    if sources.day10:
        prof = sources.day10.parse_experience(resume_text, "candidate")
        jobs = [(r.job_title, r.company, r.start_date, r.end_date) for r in prof.roles]
        parser = "Day 10 parse_experience"
    else:
        jobs = _parse_roles_fallback(resume_text)
        parser = "built-in fallback parser"
    month_weight, rows = {}, []
    end_idx = AS_OF.year * 12 + AS_OF.month - 1
    for title, company, start, end in jobs:
        w, why = title_relevance(title, role_id, skills, sources)
        s = start.year * 12 + start.month - 1
        e = min(end_idx, (end.year * 12 + end.month - 1) if end else end_idx)
        for m in range(s, e + 1):                # months s..e, both included; empty when e < s
            month_weight[m] = max(month_weight.get(m, 0.0), w)
        rows.append({"title": title, "company": company, "start": start.isoformat()[:7],
                     "end": end.isoformat()[:7] if end else "Present", "months": max(0, e - s + 1), "weight": w,
                     "why": why})
    relevant = round(sum(month_weight.values()) / 12, 2)
    total = round(len(month_weight) / 12, 2)
    return {"parser": parser, "as_of": AS_OF.isoformat(), "total_years": total, "relevant_years": relevant,
            "jobs": rows, "skills": skills}


# ---------------------------------------------------------------------------
# 7) Interview planner: quotas, domain allocation, time budget
# ---------------------------------------------------------------------------
def allocate(weights, n, must=()):
    """Largest-remainder share of n questions by weight; must-cover domains are guaranteed one."""
    raw = {d: n * w for d, w in weights.items()}
    alloc = {d: int(math.floor(v)) for d, v in raw.items()}
    order = sorted(weights, key=lambda d: (-(raw[d] - alloc[d]), -weights[d], d))
    for d in order[:n - sum(alloc.values())]:
        alloc[d] += 1
    for d in must:
        if d in alloc and alloc[d] == 0 and n >= len(must):
            donors = [x for x in alloc if alloc[x] > 0 and (x not in must or alloc[x] > 1)]
            donor = min(donors, key=lambda x: (x in must, weights[x], x))
            alloc[donor] -= 1
            alloc[d] = 1
    return {d: k for d, k in alloc.items() if k}


def round_robin(alloc, weights):
    """Interleave domains (heaviest first) so the difficulty staircase runs across domains."""
    left = dict(alloc)
    seq = []
    while any(left.values()):
        for d in sorted(left, key=lambda x: (-weights[x], x)):
            if left[d]:
                seq.append(d)
                left[d] -= 1
    return seq


def band_weights(role_id, band, weights=None):
    """Experience shifts emphasis to design: mid moves 10% and senior 20% of the weight to the
    role's design domain (if it has one)."""
    w = dict(weights or ROLES[role_id]["weights"])
    shift, dd = BANDS[band]["design_shift"], ROLES[role_id].get("design_domain")
    if shift and dd:
        w = {d: v * (1 - shift) for d, v in w.items()}
        w[dd] = w.get(dd, 0.0) + shift
    return {d: round(v, 4) for d, v in sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))}


def planned_minutes(band):
    """Minutes per section at the band's bar level, including one expected probe in the experience
    and conceptual sections."""
    b, probe = BANDS[band], CONFIG["minutes"]["probe"]
    m = {"INTRODUCTION": item_minutes("intro", 0), "WRAP_UP": item_minutes("wrap", 0),
         "EXPERIENCE": b["quota"]["EXPERIENCE"] * item_minutes("experience", b["bar"]) + probe,
         "CONCEPTUAL": b["quota"]["CONCEPTUAL"] * item_minutes("conceptual", b["bar"]) + probe,
         "SCENARIO": sum(item_minutes("scenario", L, CONFIG["stages_for_level"][L]) for L in b["scenario_plan"])}
    return {s: round(m[s], 2) for s in SECTION_ORDER}


@dataclass
class InterviewPlan:
    plan_id: str
    role: str
    role_title: str
    band: str
    years: float
    years_source: str
    boundary: bool
    window: list
    start_level: int
    bar: int
    weights: dict
    allocation: dict
    sequence: list
    experience_skills: list
    quota: dict
    minutes: dict
    budget: int
    deadlines: dict
    notes: list

    def to_dict(self):
        return dict(self.__dict__)


def experience_skills(skills, weights, n, sources):
    """Skills for the experience questions: the candidate's skills in the plan's domains, heaviest
    domain first; the domain's first skill when the resume names none."""
    ranked = sorted({s for s in skills if sources.skill_domain.get(s) in weights and s != "System Design"},
                    key=lambda s: (-weights[sources.skill_domain[s]], skills.index(s)))
    picked, used = [], set()
    for s in ranked:                       # one skill per domain first, then repeats
        if sources.skill_domain[s] not in used:
            picked.append(s)
            used.add(sources.skill_domain[s])
    picked += [s for s in ranked if s not in picked]
    if not picked:
        picked = [DOMAINS[d]["skills"][0] for d in list(weights) if d != "system_design"][:n]
    return [picked[i % len(picked)] for i in range(n)]


def plan_interview(role_id, years, sources, weights=None, skills=(), years_source="stated", requisition=None,
                   plan_id=None):
    eb = experience_band(years)
    band = eb["band"]
    b = BANDS[band]
    w = band_weights(role_id, band, weights)
    quota = dict(b["quota"])
    alloc = allocate(w, quota["CONCEPTUAL"], ROLES[role_id]["must_cover"])
    minutes = planned_minutes(band)
    total = sum(minutes.values())
    cb = CONFIG["budget"]
    budget = int(math.ceil(total * (1 + cb["slack"]) / cb["round_to"]) * cb["round_to"])
    deadlines, acc = {}, 0.0
    for s in SECTION_ORDER:
        acc += minutes[s] * (1 + cb["slack"])
        deadlines[s] = round(acc, 2)
    notes = [eb["why"]]
    if requisition and requisition.get("band"):
        lo, hi = requisition["band"]
        if not lo <= years <= hi:
            notes.append(f"relevant years {years} outside the requisition band {lo}-{hi}: a recruiter confirms the round")
    return InterviewPlan(plan_id or f"{role_id}:{band}:{years}", role_id, ROLES[role_id]["title"], band, round(years, 2),
                         years_source, eb["boundary"], eb["window"], eb["start"], b["bar"], w, alloc,
                         round_robin(alloc, w), experience_skills(list(skills), w, quota["EXPERIENCE"], sources),
                         quota, minutes, budget, deadlines, notes)


# ---------------------------------------------------------------------------
# 8) Answer signal (Day 47 hook) and level estimate
# ---------------------------------------------------------------------------
@dataclass
class AnswerSignal:
    grade: str                  # strong | adequate | weak | no_answer
    coverage: float = None      # share of key points covered (text answers)
    matched: tuple = ()
    words: int = 0
    source: str = "provisional_keypoint"


NO_ANSWER = re.compile(r"^\s*(i\s*(do\s*not|don'?t)\s*know|no idea|not sure|pass|skip|no)\b[\s.!]*$", re.I)


def _kp_hit(kp, text):
    for alt in kp.lower().split("|"):
        alt = alt.strip()
        if not alt:
            continue
        if len(alt) <= 4 and re.fullmatch(r"[a-z0-9]+", alt):
            if re.search(r"\b" + re.escape(alt) + r"\b", text):
                return True
        elif alt in text:
            return True
    return False


def keypoint_signal(answer, key_points):
    """Provisional grade from key-point coverage. Day 47's scoring engine replaces it; the session
    only needs the grade to choose the next difficulty and whether to probe."""
    cfg = CONFIG["signal"]
    text = " ".join((answer or "").lower().split())
    words = len(text.split())
    if words < cfg["min_words"] or NO_ANSWER.match(text):
        return AnswerSignal("no_answer", 0.0, (), words)
    hits = tuple(kp_label(k) for k in key_points if _kp_hit(k, text))
    cov = round(len(hits) / max(1, len(key_points)), 3)
    if cov >= cfg["strong_coverage"] and words >= cfg["strong_words"]:
        g = "strong"
    elif cov >= cfg["adequate_coverage"]:
        g = "adequate"
    else:
        g = "weak"
    return AnswerSignal(g, cov, hits, words)


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def grade_probs(theta, level, slope=None):
    """Response model shared by the simulator and the estimator: P(grade | ability theta, level)."""
    k = slope or CONFIG["estimator"]["slope"]
    x = theta - level
    p_none = 0.6 * _sig(-k * (x + 1.5))
    p_ok, p_strong = _sig(k * (x + 0.5)), _sig(k * (x - 0.5))
    return {"strong": (1 - p_none) * p_strong, "adequate": (1 - p_none) * (p_ok - p_strong),
            "weak": (1 - p_none) * (1 - p_ok), "no_answer": p_none}


GRID = [round(i * CONFIG["estimator"]["grid_step"], 4) for i in range(int(6 / CONFIG["estimator"]["grid_step"]) + 1)]
_LOGLIK = {}


def _loglik(level, grade):
    key = (level, grade)
    if key not in _LOGLIK:
        _LOGLIK[key] = [math.log(max(1e-12, grade_probs(t, level)[grade])) for t in GRID]
    return _LOGLIK[key]


class LevelEstimator:
    """Grid posterior over ability (0-6) from graded answers, with the experience band as the prior."""

    def __init__(self, prior_mean):
        sd = CONFIG["estimator"]["prior_sd"]
        self.grid = GRID
        self.logp = [-(t - prior_mean) ** 2 / (2 * sd ** 2) for t in self.grid]
        self.items = 0

    def add(self, level, grade, weight=1.0):
        self.logp = [a + weight * b for a, b in zip(self.logp, _loglik(level, grade))]
        self.items += 1

    def summary(self):
        mx = max(self.logp)
        p = [math.exp(v - mx) for v in self.logp]
        z = sum(p)
        p = [v / z for v in p]
        mean = sum(t * v for t, v in zip(self.grid, p))
        sd = math.sqrt(sum((t - mean) ** 2 * v for t, v in zip(self.grid, p)))
        tail = (1 - CONFIG["estimator"]["interval"]) / 2
        acc, lo, hi = 0.0, self.grid[0], self.grid[-1]
        for t, v in zip(self.grid, p):
            acc += v
            if acc < tail:
                lo = t
            if acc < 1 - tail:
                hi = t
        return {"theta": round(mean, 2), "sd": round(sd, 2), "level": max(0, min(5, int(math.floor(mean + 0.5)))),
                "interval80": [round(lo, 2), round(hi, 2)], "items": self.items}


# ---------------------------------------------------------------------------
# 9) Difficulty progression
# ---------------------------------------------------------------------------
class Staircase:
    """Conceptual-section difficulty (rules P1-P6). adaptive=False holds the start level: the
    fixed-form baseline used in the validation."""

    def __init__(self, window, start, adaptive=True):
        self.lo, self.hi = window
        self.level = start
        self.adaptive = adaptive
        self.ceiling_hits = 0
        self.weak_run = 0
        self.path = []

    def update(self, grade, probe_grade=None, asked=None):
        """Move from the level actually asked (a nearest-level fallback may differ from the target)."""
        L = self.level if asked is None else int(asked)
        if grade == "strong":
            if L >= self.hi:
                rule = "P6"
                self.ceiling_hits += 1
            else:
                rule, L = "P1", L + 1
        elif grade == "adequate":
            rule = "P2"
        elif grade == "weak" and probe_grade in ("strong", "adequate") and self.weak_run == 0:
            rule = "P3"
        elif grade == "weak":
            rule, L = "P4", max(self.lo, L - 1)
        else:
            rule, L = "P5", max(self.lo, L - 1)
        self.weak_run = self.weak_run + 1 if grade in ("weak", "no_answer") else 0
        if self.adaptive:
            self.level = L
        self.path.append((grade, rule, self.level))
        return rule


def scenario_level(plan, stair_level, done, last_level=None, last_outcome=None, adaptive=True):
    """Rules S1-S3: where the next scenario starts."""
    lo, hi = max(2, plan.window[0]), plan.window[1]
    senior = plan.band == "senior"
    if senior and done == plan.quota["SCENARIO"] - 1:
        return 5, "S2"
    if not adaptive:
        return max(2, min(plan.bar, hi - 1 if senior else hi)), "S1"
    if done == 0 or last_level is None:
        L, rule = stair_level, "S1"
    else:
        L = last_level + {"strong": 1, "adequate": 0}.get(last_outcome, -1)
        rule = "S3"
    L = max(lo, min(hi, L))
    return (min(L, 4) if senior else L), rule


def scenario_outcome(grades):
    if not grades:
        return "no_answer"
    m = sum(GRADE_POINTS[g] for g in grades) / len(grades)
    return "strong" if m >= 0.8 else "adequate" if m >= 0.5 else "weak" if m > 0.15 else "no_answer"


# ---------------------------------------------------------------------------
# 10) Interview flow: state machine (deliverable 3)
# ---------------------------------------------------------------------------
STATES = {
    "SCHEDULED": "plan built from the requisition, resume and HR-round handover; waiting for the candidate",
    "READY_CHECK": "consent, identity and microphone check",
    "INTRODUCTION": "warm-up question; confirms the stack (not scored)",
    "EXPERIENCE": "experience-based questions on resume claims",
    "CONCEPTUAL": "conceptual questions on the difficulty staircase",
    "SCENARIO": "staged scenario problems",
    "WRAP_UP": "candidate questions and close (not scored)",
    "PAUSED": "connection lost or agreed break; the interview clock stops",
    "COMPLETED": "finished; evidence goes to scoring (Day 47)",
    "CANCELLED": "consent declined; nothing is recorded",
    "ESCALATED": "handed to a person (technical failure, integrity alert, request)",
    "ABANDONED": "not back within the pause limit; may be rescheduled",
    "WITHDRAWN": "the candidate chose to stop",
}
ACTIVE = ("INTRODUCTION", "EXPERIENCE", "CONCEPTUAL", "SCENARIO", "WRAP_UP")
SCORED = ("EXPERIENCE", "CONCEPTUAL", "SCENARIO")
TERMINAL = ("COMPLETED", "CANCELLED", "ESCALATED", "ABANDONED", "WITHDRAWN")
GROUPS = {"@ACTIVE": ACTIVE, "@SCORED": SCORED, "@TIMED": ("INTRODUCTION",) + SCORED,
          "@LIVE": ("READY_CHECK",) + ACTIVE + ("PAUSED",)}
TURN_STATES = {"NEXT": "choose the next item (question, stage) or finish the section",
               "ASK": "deliver the question (spoken and on screen)", "LISTEN": "capture the answer (ASR)",
               "EVALUATE": "grade the answer (AnswerSignal), apply progression rules",
               "PROBE": "one follow-up: simplify, deepen or hint", "DONE": "section finished"}
EVENTS = {
    "start": "candidate opens the session", "device_check_failed": "mic/camera/network check failed",
    "consent_given": "candidate accepts recording and AI evaluation", "consent_declined": "candidate declines",
    "section_done": "section quota or time used", "time_exhausted": "hard time limit reached",
    "no_answer_limit": "3 consecutive no-answers", "disconnect": "connection lost", "break_requested": "candidate asks for a break",
    "reconnect": "candidate is back", "pause_timeout": "pause limit passed", "integrity_alert": "Day 49 integrity signal",
    "behavior_note": "Day 48 behaviour signal", "human_requested": "candidate asks for a person", "withdraw": "candidate stops",
    "question_delivered": "question spoken", "answer_received": "answer captured", "clarify_request": "'can you repeat?'",
    "silence_timeout": "no speech for 20 s", "skip_request": "candidate skips", "signal_ready": "grade available",
    "select": "selector ran",
}
GUARDS = {
    "retries_left": ("device retries < 2", lambda c: c.get("retries", 0) < CONFIG["limits"]["device_retries"]),
    "break_left": ("no break used yet", lambda c: c.get("breaks", 0) < CONFIG["limits"]["breaks"]),
    "within_pause_limit": ("pause <= 10 min", lambda c: c.get("pause_minutes", 0) <= CONFIG["limits"]["pause_max_min"]),
    "severity_high": ("integrity severity is high", lambda c: c.get("severity") == "high"),
    "clarifications_left": ("rephrasings < 2 for this question",
                            lambda c: c.get("clarifications", 0) < CONFIG["limits"]["clarifications"]),
    "nudge_left": ("no nudge yet for this question", lambda c: c.get("nudges", 0) < CONFIG["limits"]["nudges"]),
    "probe_needed": ("progression rules ask for a follow-up and the probe budget allows", lambda c: bool(c.get("probe"))),
    "item_available": ("quota, section deadline and bank allow another item", lambda c: bool(c.get("item"))),
}


@dataclass
class Transition:
    src: str
    event: str
    dst: str
    guard: str = None
    note: str = ""


T = Transition
MACRO_TRANSITIONS = [
    T("SCHEDULED", "start", "READY_CHECK", None, "open the session, load the plan"),
    T("READY_CHECK", "device_check_failed", "READY_CHECK", "retries_left", "retry the check"),
    T("READY_CHECK", "device_check_failed", "ESCALATED", None, "technical failure: a coordinator takes over"),
    T("READY_CHECK", "consent_declined", "CANCELLED", None, "nothing recorded"),
    T("READY_CHECK", "consent_given", "INTRODUCTION", None, "start the interview clock"),
    T("INTRODUCTION", "section_done", "EXPERIENCE"),
    T("EXPERIENCE", "section_done", "CONCEPTUAL"),
    T("CONCEPTUAL", "section_done", "SCENARIO", None, "scenario level from the staircase (S1)"),
    T("SCENARIO", "section_done", "WRAP_UP"),
    T("WRAP_UP", "section_done", "COMPLETED", None, "evidence to scoring"),
    T("WRAP_UP", "time_exhausted", "COMPLETED", None, "close now; candidate questions go to the recruiter"),
    T("@TIMED", "time_exhausted", "WRAP_UP", None, "hard limit: skip to wrap-up"),
    T("@SCORED", "no_answer_limit", "WRAP_UP", None, "early stop (P7), flagged"),
    T("@ACTIVE", "disconnect", "PAUSED", None, "remember the interrupted question"),
    T("@ACTIVE", "break_requested", "PAUSED", "break_left", "one agreed break"),
    T("@ACTIVE", "break_requested", "=", None, "break already used: continue"),
    T("PAUSED", "reconnect", "<resume>", "within_pause_limit", "re-ask the interrupted question"),
    T("PAUSED", "reconnect", "ABANDONED", None, "back too late"),
    T("PAUSED", "pause_timeout", "ABANDONED"),
    T("@ACTIVE", "integrity_alert", "ESCALATED", "severity_high", "Day 49: a person reviews now"),
    T("@ACTIVE", "integrity_alert", "=", None, "low/medium: logged, interview continues"),
    T("@ACTIVE", "behavior_note", "=", None, "Day 48: logged only"),
    T("@ACTIVE", "human_requested", "ESCALATED"),
    T("@LIVE", "withdraw", "WITHDRAWN"),
]
TURN_TRANSITIONS = [
    T("NEXT", "select", "ASK", "item_available", "next question or scenario stage"),
    T("NEXT", "select", "DONE", None, "fires section_done"),
    T("ASK", "question_delivered", "LISTEN"),
    T("LISTEN", "answer_received", "EVALUATE"),
    T("LISTEN", "clarify_request", "ASK", "clarifications_left", "rephrase"),
    T("LISTEN", "clarify_request", "LISTEN", None, "limit reached: invite a best attempt"),
    T("LISTEN", "silence_timeout", "LISTEN", "nudge_left", "nudge once"),
    T("LISTEN", "silence_timeout", "EVALUATE", None, "recorded as no answer"),
    T("LISTEN", "skip_request", "EVALUATE", None, "recorded as no answer"),
    T("EVALUATE", "signal_ready", "PROBE", "probe_needed", "simplify / deepen / hint"),
    T("EVALUATE", "signal_ready", "NEXT", None, "progression rule applied"),
    T("PROBE", "question_delivered", "LISTEN"),
]
TURN_EVENTS = {t.event for t in TURN_TRANSITIONS}


class IllegalTransition(RuntimeError):
    pass


def _src_match(src, state):
    return state in GROUPS[src] if src.startswith("@") else src == state


class InterviewFSM:
    """Two-level state machine: macro states (sections, pause, terminals) and, inside each active
    section, the turn loop. Every fired event is checked against the tables and traced."""

    def __init__(self, clock=lambda: 0.0):
        self.state, self.turn, self.resume = "SCHEDULED", None, None
        self.trace, self.used = [], set()
        self.clock = clock

    @property
    def terminal(self):
        return self.state in TERMINAL

    def fire(self, event, **ctx):
        turn = event in TURN_EVENTS
        table = TURN_TRANSITIONS if turn else MACRO_TRANSITIONS
        current = self.turn if turn else self.state
        if turn and self.state not in ACTIVE:
            raise IllegalTransition(f"turn event {event} outside a section (state {self.state})")
        for i, tr in enumerate(table):
            if tr.event != event or not _src_match(tr.src, current):
                continue
            if tr.guard and not GUARDS[tr.guard][1](ctx):
                continue
            self.used.add(("turn" if turn else "macro", i))
            self._apply(tr, turn, current, ctx)
            return tr
        raise IllegalTransition(f"{event} is not allowed in {current}")

    def _apply(self, tr, turn, current, ctx):
        if turn:
            self.turn = tr.dst
            self._log("turn", current, tr, ctx)
            if tr.dst == "DONE":
                self.fire("section_done")
            return
        before = self.state
        if tr.dst == "=":
            pass
        elif tr.dst == "<resume>":
            self.state, self.turn = self.resume
            self.resume = None
        elif tr.dst == "PAUSED":
            self.resume = (self.state, "ASK" if self.turn in ("LISTEN", "ASK", "PROBE") else self.turn)
            self.state, self.turn = "PAUSED", None
        else:
            self.state = tr.dst
            self.turn = "NEXT" if tr.dst in ACTIVE else None
        self._log("macro", before, tr, ctx)

    def _log(self, machine, frm, tr, ctx):
        dst = {"=": frm, "<resume>": self.state}.get(tr.dst, tr.dst)
        row = {"t": round(self.clock(), 2), "machine": machine, "from": frm, "event": tr.event, "to": dst}
        if tr.guard:
            row["guard"] = tr.guard
        note = ctx.get("note") or tr.note
        if note:
            row["note"] = note
        self.trace.append(row)


def validate_fsm():
    """Static checks: known states and events, reachability, every live state reaches a terminal,
    terminals are final, and guarded rows are ordered so that each (state, event) is deterministic."""
    issues = []
    macro_states = set(STATES)
    for tr in MACRO_TRANSITIONS:
        srcs = GROUPS.get(tr.src, (tr.src,))
        for s in srcs:
            if s not in macro_states:
                issues.append(f"unknown source {s}")
        if tr.dst not in macro_states and tr.dst not in ("=", "<resume>"):
            issues.append(f"unknown target {tr.dst}")
        if tr.event not in EVENTS:
            issues.append(f"unknown event {tr.event}")
        if tr.guard and tr.guard not in GUARDS:
            issues.append(f"unknown guard {tr.guard}")
    edges = {s: set() for s in macro_states}
    for tr in MACRO_TRANSITIONS:
        for s in GROUPS.get(tr.src, (tr.src,)):
            if tr.dst == "=":
                continue
            targets = ACTIVE if tr.dst == "<resume>" else (tr.dst,)
            edges[s].update(targets)
    reach, stack = {"SCHEDULED"}, ["SCHEDULED"]
    while stack:
        for n in edges[stack.pop()]:
            if n not in reach:
                reach.add(n)
                stack.append(n)
    issues += [f"unreachable state {s}" for s in macro_states - reach]
    for s in macro_states - set(TERMINAL):
        seen, stack, ok = {s}, [s], False
        while stack and not ok:
            for n in edges[stack.pop()]:
                ok = ok or n in TERMINAL
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        if not ok:
            issues.append(f"{s} cannot reach a terminal state")
    for s in TERMINAL:
        if edges[s]:
            issues.append(f"terminal {s} has outgoing transitions")
    for table, name, states in ((MACRO_TRANSITIONS, "macro", macro_states), (TURN_TRANSITIONS, "turn", set(TURN_STATES))):
        rows = {}
        for tr in table:
            for s in GROUPS.get(tr.src, (tr.src,)):
                rows.setdefault((s, tr.event), []).append(tr)
        for (s, e), rs in rows.items():
            if any(r.guard is None for r in rs[:-1]):
                issues.append(f"{name}: ({s}, {e}) has an unguarded row before others - later rows unreachable")
        if name == "turn":
            tedges = {}
            for tr in table:
                tedges.setdefault(tr.src, set()).add(tr.dst)
            for s in states - {"DONE"}:
                seen, stack = {s}, [s]
                while stack:
                    for n in tedges.get(stack.pop(), ()):
                        if n not in seen:
                            seen.add(n)
                            stack.append(n)
                if "DONE" not in seen:
                    issues.append(f"turn state {s} cannot reach DONE")
    return {"ok": not issues, "issues": issues, "macro_states": len(macro_states), "turn_states": len(TURN_STATES),
            "macro_transitions": len(MACRO_TRANSITIONS), "turn_transitions": len(TURN_TRANSITIONS),
            "events": len(EVENTS), "guards": len(GUARDS)}


# ---------------------------------------------------------------------------
# 11) Candidates: simulated (latent ability) and console
# ---------------------------------------------------------------------------
def _rng(seed):
    return random.Random(int(hashlib.sha256(str(seed).encode()).hexdigest()[:12], 16))


class SimCandidate:
    """Latent-ability candidate: answers are drawn from grade_probs(theta + domain offset, level).
    'script' maps a turn number to an interrupt (disconnect, break, integrity_high/low, withdraw...)."""

    def __init__(self, cid, theta, offsets=None, seed=0, speed=1.0, script=None, consent=True, device_failures=0,
                 p_clarify=0.05, p_silence=0.03, long_pause=None, p_repeat=0.3, p_skip=0.3):
        self.cid, self.theta, self.offsets = cid, theta, offsets or {}
        self.rng = _rng(f"cand|{seed}")
        self.speed, self.script = speed, dict(script or {})
        self.consent, self.device_failures = consent, device_failures
        self.p_clarify, self.p_silence, self.long_pause = p_clarify, p_silence, long_pause
        self.p_repeat, self.p_skip = p_repeat, p_skip
        self.last = None

    def listen(self, item, turn_no, attempt):
        """One listening attempt: a scripted interrupt, 'clarify' or 'silence' (which may repeat),
        a skip when the question is far above the candidate, otherwise an answer."""
        if attempt == 0:
            self.last = None
            if turn_no in self.script:
                return self.script.pop(turn_no)
        r = self.rng.random()
        if self.last in ("clarify", "silence"):
            ev = self.last if r < self.p_repeat else "answer"
        elif attempt == 0 and r < self.p_clarify:
            ev = "clarify"
        elif attempt == 0 and r < self.p_clarify + self.p_silence:
            ev = "silence"
        else:
            th = self.theta + self.offsets.get(item["domain"], 0.0)
            far = item["q"].qtype in ("conceptual", "scenario") and th - item["level"] < -1.5
            ev = "skip" if far and attempt == 0 and self.rng.random() < self.p_skip else "answer"
        self.last = ev
        return ev

    def answer(self, item, level, domain):
        th = self.theta + self.offsets.get(domain, 0.0)
        probs = grade_probs(th, level)
        r, acc = self.rng.random(), 0.0
        for g in GRADES:
            acc += probs[g]
            if r < acc:
                return AnswerSignal(g, source="simulated")
        return AnswerSignal("weak", source="simulated")

    def pause_minutes(self):
        """Minutes away; 'late' comes back after the limit, 'gone' never comes back (None)."""
        if self.long_pause == "gone":
            return None
        if self.long_pause == "late":
            return 15.0
        return round(1 + 3 * self.rng.random(), 1)


class ConsoleCandidate:
    """A person at the console. Commands: /repeat, /skip, /pause, /quit; an empty line is silence."""

    def __init__(self):
        self.consent, self.device_failures, self.speed, self.text = True, 0, 1.0, ""

    def listen(self, item, turn_no, attempt):
        try:
            line = input("  > ").strip()
        except EOFError:
            return "withdraw"
        cmd = {"/repeat": "clarify", "/skip": "skip", "/pause": "disconnect", "/quit": "withdraw", "": "silence"}
        if line in cmd:
            return cmd[line]
        self.text = line
        return "answer"

    def answer(self, item, level, domain):
        return keypoint_signal(self.text, item["key_points"])

    def pause_minutes(self):
        return 1.0


# ---------------------------------------------------------------------------
# 12) Interview session: the flow controller driving the state machine
# ---------------------------------------------------------------------------
class TechnicalInterviewSession:
    def __init__(self, plan, h, cand, seed="demo", adaptive=True, say=None):
        self.plan, self.h, self.cand, self.seed, self.adaptive = plan, h, cand, seed, adaptive
        self.say = say
        self.clock = 0.0
        self.paused = 0.0
        self.fsm = InterviewFSM(lambda: self.clock)
        self.stair = Staircase(plan.window, plan.start_level, adaptive)
        self.est = LevelEstimator(plan.bar)
        self.asked, self.records = set(), []
        self.count = {s: 0 for s in SECTION_ORDER}
        self.turn_no = 0
        self.none_streak = 0
        self.probes = 0
        self.breaks = 0
        self.prefer = ()
        self.scen = None            # current scenario: {"q", "level", "stage", "grades", "hint_used", "rule"}
        self.scen_done = []         # [(level, outcome)]
        self.flags = []
        self.fallbacks = 0

    # -- helpers ----------------------------------------------------------
    def _fire(self, event, **ctx):
        return self.fsm.fire(event, **ctx)

    def _emit(self, text):
        if self.say:
            self.say(text)

    def _late(self, section, minutes):
        cb = CONFIG["budget"]
        return self.clock + minutes > self.plan.deadlines[section] + cb["section_slack_min"]

    def _over_hard_limit(self):
        return self.clock >= self.plan.budget + CONFIG["budget"]["hard_grace_min"]

    # -- item selection per section ------------------------------------------------
    def _next_item(self):
        sec, p, n = self.fsm.state, self.plan, self.count[self.fsm.state]
        if sec == "INTRODUCTION":
            return None if n else self._item(self.h.intro, 0, text=self.h.intro.text.format(stack=ROLES[p.role]["stack"]))
        if sec == "WRAP_UP":
            return None if n else self._item(self.h.wrap, 0)
        if sec == "EXPERIENCE":
            if n >= p.quota["EXPERIENCE"] or self._late(sec, item_minutes("experience", p.bar)):
                return None
            q = self.h.experience[p.band][n % len(self.h.experience[p.band])]
            skill = p.experience_skills[n % len(p.experience_skills)]
            dom = SOURCES_SKILL_DOMAIN.get(skill) or max(p.weights, key=p.weights.get)
            return self._item(q, p.bar, text=q.text.format(skill=skill), domain=dom, skill=skill)
        if sec == "CONCEPTUAL":
            if n >= p.quota["CONCEPTUAL"]:
                return None
            if self._late(sec, item_minutes("conceptual", self.stair.level)):
                return None
            for k in range(len(p.sequence)):
                dom = p.sequence[(n + k) % len(p.sequence)]
                q, L = select_conceptual(self.h, dom, self.stair.level, self.asked, self.seed, self.prefer)
                if q:
                    if L != self.stair.level or k:
                        self.fallbacks += 1
                    return self._item(q, L, domain=dom, rule=f"staircase L{self.stair.level}"
                                      + ("" if L == self.stair.level else f" -> nearest L{L}"))
            return None
        if sec == "SCENARIO":
            return self._next_scenario_item()
        return None

    def _next_scenario_item(self):
        p, s = self.plan, self.scen
        stages_for = CONFIG["stages_for_level"]
        if s:
            weak_run = 0
            for g in reversed(s["grades"]):
                if g in ("weak", "no_answer"):
                    weak_run += 1
                else:
                    break
            more = s["stage"] < min(len(s["q"].stages), stages_for[s["level"]])
            stop = weak_run >= CONFIG["limits"]["weak_stages_stop"]
            if more and not stop and not self._over_hard_limit() and not self._reserve_design(s["level"]):
                return self._stage_item()
            outcome = scenario_outcome(s["grades"])
            self.scen_done.append((s["level"], outcome))
            s["outcome"] = outcome
            if stop:
                s["stopped"] = "S4"
            self.scen = None
        done = len(self.scen_done)
        if done >= p.quota["SCENARIO"]:
            return None
        last = self.scen_done[-1] if self.scen_done else (None, None)
        L, rule = scenario_level(p, self.stair.level, done, last[0], last[1], self.adaptive)
        two_stages = item_minutes("scenario", L, 2)
        if self.clock + two_stages > p.budget + CONFIG["budget"]["hard_grace_min"]:
            return None
        q, got = select_scenario(self.h, p.role, L, self.asked, self.seed)
        if not q:
            return None
        if got != L:
            self.fallbacks += 1
        self.asked.add(q.qid)
        self.scen = {"q": q, "level": got, "stage": 0, "grades": [], "hint_used": False, "rule": rule}
        return self._stage_item()

    def _reserve_design(self, level):
        """S2: a senior's first scenario ends early if another stage would leave no room for the
        system design problem (two L5 stages) inside budget + grace."""
        p = self.plan
        if p.band != "senior" or self.scen_done:
            return False
        limit = p.budget + CONFIG["budget"]["hard_grace_min"]
        return self.clock + item_minutes("scenario", level, 1) + item_minutes("scenario", 5, 2) > limit

    def _stage_item(self):
        s = self.scen
        prompt, kps = s["q"].stages[s["stage"]]
        text = (s["q"].text + " " + prompt) if s["stage"] == 0 else prompt
        dom = s["q"].domains[s["stage"] % len(s["q"].domains)]
        return self._item(s["q"], s["level"], text=text, domain=dom, stage=s["stage"], key_points=kps, rule=s["rule"])

    def _item(self, q, level, text=None, domain=None, skill=None, stage=None, key_points=None, rule=""):
        return {"q": q, "level": level, "text": text or q.text, "domain": domain or q.domain, "skill": skill,
                "stage": stage, "key_points": tuple(key_points if key_points is not None else q.key_points), "rule": rule}

    # -- one turn ---------------------------------------------------------------
    def _listen(self, item, probe=False):
        """ASK -> LISTEN loop until an answer, a no-answer, or the interview leaves the section."""
        self._fire("question_delivered")
        self._emit(("    probe: " if probe else f"[{self.fsm.state} L{item['level']}] ") + item["text"])
        clar = nudges = attempt = 0
        while True:
            ev = self.cand.listen(item, self.turn_no, attempt)
            attempt += 1
            if ev in ("disconnect", "break"):
                if ev == "break":
                    self._fire("break_requested", breaks=self.breaks)
                    self.breaks += 1
                    if self.fsm.state != "PAUSED":
                        continue
                else:
                    self._fire("disconnect")
                mins = self.cand.pause_minutes()
                if mins is None:                      # never came back: the pause timer closes the session
                    self.paused += CONFIG["limits"]["pause_max_min"]
                    self._fire("pause_timeout")
                    return None
                self.paused += mins
                self._fire("reconnect", pause_minutes=mins, note=f"paused {mins} min")
                if self.fsm.terminal:
                    return None
                self._fire("question_delivered", note="re-asked after the pause")
                continue
            if ev in ("integrity_high", "integrity_low"):
                sev = "high" if ev == "integrity_high" else "low"
                self._fire("integrity_alert", severity=sev, note=f"integrity signal ({sev})")
                if self.fsm.terminal:
                    return None
                self.flags.append(f"integrity_{sev}@turn{self.turn_no}")
                continue
            if ev == "behavior":
                self._fire("behavior_note", note="behaviour signal logged")
                continue
            if ev in ("withdraw", "human"):
                self._fire("withdraw" if ev == "withdraw" else "human_requested")
                return None
            if ev == "clarify":
                tr = self._fire("clarify_request", clarifications=clar)
                clar += 1
                self.clock += CONFIG["minutes"]["clarify"]
                if tr.dst == "ASK":
                    self._fire("question_delivered", note="rephrased")
                    self._emit("    (again) " + item["text"])
                else:
                    self._emit("    (please give it your best attempt)")
                continue
            if ev == "silence":
                tr = self._fire("silence_timeout", nudges=nudges)
                nudges += 1
                self.clock += CONFIG["minutes"]["nudge"]
                if tr.dst == "EVALUATE":
                    return AnswerSignal("no_answer", source="silence")
                self._emit("    (take your time - a short answer is fine)")
                continue
            if ev == "skip":
                self._fire("skip_request")
                return AnswerSignal("no_answer", source="skipped")
            self._fire("answer_received")
            q = item["q"]
            stage_min = item_minutes("scenario", item["level"], 1) if q.qtype == "scenario" else None
            mins = CONFIG["minutes"]["probe"] if probe else stage_min or item_minutes(q.qtype, item["level"])
            self.clock += mins * self.cand.speed
            return self.cand.answer(item, item["level"], item["domain"])

    def _ask(self, item):
        q, sec = item["q"], self.fsm.state
        self.turn_no += 1
        t0 = round(self.clock, 2)
        if q.qtype != "scenario":
            self.asked.add(q.qid)
        sig = self._listen(item)
        if sig is None:
            return
        rec = {"seq": self.turn_no, "t0": t0, "t": round(self.clock, 2), "section": sec, "qid": q.qid, "type": q.qtype,
               "domain": item["domain"], "topic": q.topic, "level": item["level"], "stage": item["stage"],
               "grade": sig.grade if sec in SCORED else "not_scored", "selection": item["rule"]}
        if item["skill"]:
            rec["skill"] = item["skill"]
        if sig.coverage is not None and sig.source == "provisional_keypoint":
            rec["coverage"], rec["matched"] = sig.coverage, list(sig.matched)
        probe_kind = self._probe_kind(q, sig.grade)
        self._fire("signal_ready", probe=probe_kind)
        probe_sig = None
        if probe_kind:
            self.probes += 1
            plevel = {"simplify": item["level"] - 1, "deepen": item["level"] + 0.5, "hint": item["level"] - 0.5}[probe_kind]
            pitem = dict(item, text=q.probe, level=plevel)
            probe_sig = self._listen(pitem, probe=True)
            if probe_sig is None:
                return
            rec["probe"] = {"kind": probe_kind, "level": plevel, "grade": probe_sig.grade}
            self._fire("signal_ready", probe=None)
        self._record(rec, item, sig, probe_sig)

    def _probe_kind(self, q, grade):
        if self.probes >= CONFIG["limits"]["probes_per_interview"] or self.fsm.state not in SCORED:
            return None
        if q.qtype == "conceptual" and grade == "weak":
            return "simplify"
        if q.qtype == "experience" and grade == "adequate":
            return "deepen"                                          # E1
        if q.qtype == "scenario" and grade == "weak" and not self.scen["hint_used"]:
            self.scen["hint_used"] = True
            return "hint"                                            # S4
        return None

    def _record(self, rec, item, sig, probe_sig):
        sec, q = rec["section"], item["q"]
        self.count[sec] += 1
        if sec in SCORED:
            w = CONFIG["estimator"]["stage_weight"] if q.qtype == "scenario" else 1.0
            self.est.add(item["level"], sig.grade, w)
            if probe_sig:
                self.est.add(rec["probe"]["level"], probe_sig.grade, 0.5)
            self.none_streak = self.none_streak + 1 if sig.grade == "no_answer" else 0
        if q.qtype == "conceptual":
            rule = self.stair.update(sig.grade, probe_sig.grade if probe_sig else None, item["level"])
            rec["rule"], rec["next_level"] = rule, self.stair.level
            self.prefer = tuple(self.h.prerequisites(q.topic)) if rule in ("P4", "P5") else ()
        elif q.qtype == "experience" and probe_sig:
            rec["rule"] = "E1"
        elif q.qtype == "scenario":
            self.scen["grades"].append(probe_sig.grade if probe_sig and sig.grade == "weak" else sig.grade)
            self.scen["stage"] += 1
            rec["rule"] = self.scen["rule"]
        self.records.append(rec)

    # -- the whole interview -------------------------------------------------------
    def run(self):
        f = self.fsm
        self._fire("start")
        for k in range(self.cand.device_failures):
            self._fire("device_check_failed", retries=k)
            if f.terminal:
                return self.result()
        if not self.cand.consent:
            self._fire("consent_declined")
            return self.result()
        self._fire("consent_given")
        while not f.terminal:
            sec = f.state
            if sec in ACTIVE and self._over_hard_limit():
                self._fire("time_exhausted", note=f"{self.clock:.1f} min used")
                continue
            if sec in SCORED and self.none_streak >= CONFIG["limits"]["no_answer_streak"]:
                self.flags.append("early_stop_P7")
                self.none_streak = 0
                self._fire("no_answer_limit")
                continue
            item = self._next_item()
            self._fire("select", item=item)
            if item:
                self._ask(item)
        return self.result()

    def result(self):
        p = self.plan
        est = self.est.summary()
        bar, m = p.bar, CONFIG["estimator"]["flag_margin"]
        flags = list(self.flags)
        if est["items"] >= 4 and est["interval80"][1] < bar - m:
            flags.append("below_band")
        if est["items"] >= 4 and est["interval80"][0] > bar + m:
            flags.append("above_band")
        touched = set()
        for r in self.records:
            if r["section"] in SCORED and r["domain"]:
                touched.add(r["domain"])
                if r["type"] == "scenario":
                    touched.update(self.h.questions[r["qid"]].domains)
        by_section = {s: self.count[s] for s in SECTION_ORDER}
        domain_ev = {}
        for r in self.records:
            if r["section"] in SCORED and r["type"] == "conceptual":
                d = domain_ev.setdefault(r["domain"], {"asked": 0, "levels": [], "grades": []})
                d["asked"] += 1
                d["levels"].append(r["level"])
                d["grades"].append(r["grade"])
        return {"plan_id": p.plan_id, "role": p.role, "band": p.band, "terminal_state": self.fsm.state,
                "minutes": round(self.clock, 1), "paused_minutes": round(self.paused, 1), "budget": p.budget,
                "questions": len(self.records), "by_section": by_section, "probes": self.probes,
                "level_path": [p.start_level] + [lv for _, _, lv in self.stair.path],
                "scenarios": [{"level": L, "outcome": o} for L, o in self.scen_done],
                "estimate": est, "flags": flags, "fallbacks": self.fallbacks,
                "coverage": round(sum(w for d, w in p.weights.items() if d in touched), 3),
                "must_cover_hit": all(d in touched for d in ROLES[p.role]["must_cover"]),
                "domain_evidence": domain_ev, "records": self.records, "trace": self.fsm.trace,
                "transitions_used": sorted(self.fsm.used)}


SOURCES_SKILL_DOMAIN = {s: d for d, spec in DOMAINS.items() for s in spec["skills"]}


def trace_hash(res):
    keep = {k: res[k] for k in ("terminal_state", "minutes", "records", "trace")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 13) Validation on simulated interviews
# ---------------------------------------------------------------------------
def _true_level(theta):
    return max(0, min(5, int(math.floor(theta + 0.5))))


def _random_events(r):
    script, consent, device, long_pause = {}, True, 0, None
    if r.random() < 0.01:
        consent = False
    x = r.random()
    device = 1 if x < 0.03 else 3 if x < 0.04 else 0
    for name, p in (("disconnect", 0.08), ("break", 0.03), ("integrity_low", 0.03), ("integrity_high", 0.015),
                    ("withdraw", 0.01), ("human", 0.005), ("behavior", 0.05)):
        if r.random() < p:
            turn = r.randint(2, 12)
            script.setdefault(turn, name)
            if name == "break" and r.random() < 0.4:
                script.setdefault(turn + 3, "break")          # a second break request is declined
    if r.random() < 0.012:
        script.setdefault(r.randint(2, 10), "disconnect")
        long_pause = "late" if r.random() < 0.5 else "gone"
    return script, consent, device, long_pause


def simulate_population(h, sources, per_cell=None, adaptive=True, events=True):
    per_cell = per_cell or CONFIG["validation"]["per_cell"]
    cv = CONFIG["validation"]
    rows = []
    for rid in ROLES:
        for bid, band in BANDS.items():
            lo, hi = band["years"]
            for i in range(per_cell):
                seed = f"val|{rid}|{bid}|{i}"
                r = _rng(seed)
                years = round(r.uniform(lo, (hi or 12.0) - 0.05), 2)
                theta = max(0.2, min(5.8, band["bar"] + r.gauss(0, cv["theta_sd"])))
                offsets = {d: r.gauss(0, cv["domain_sd"]) for d in DOMAINS}
                script, consent, device, long_pause = _random_events(r) if events else ({}, True, 0, None)
                speed = r.uniform(0.85, 1.2)
                plan = plan_interview(rid, years, sources, plan_id=seed)
                ev = 1.0 if events else 0.0
                cand = SimCandidate(seed, theta, offsets, seed=seed, speed=speed, script=script, consent=consent,
                                    device_failures=device, long_pause=long_pause, p_clarify=0.05 * ev,
                                    p_silence=0.03 * ev, p_repeat=0.3 * ev, p_skip=0.3 * ev)
                res = TechnicalInterviewSession(plan, h, cand, seed=seed, adaptive=adaptive).run()
                res.update({"theta": round(theta, 3), "true_level": _true_level(theta), "years": years})
                rows.append(res)
    return rows


def _pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def _targeting(rows):
    """Mean distance between a conceptual question's level and the candidate's true level."""
    xs = [abs(x["level"] - r["theta"]) for r in rows for x in r["records"] if x["type"] == "conceptual"]
    return round(statistics.mean(xs), 3) if xs else None


def summarize(rows):
    done = [r for r in rows if r["terminal_state"] == "COMPLETED"]
    out = {"sessions": len(rows), "terminal_states": {}, "completed": len(done)}
    for r in rows:
        out["terminal_states"][r["terminal_state"]] = out["terminal_states"].get(r["terminal_state"], 0) + 1
    by_band = {}
    for b in BANDS:
        d = [r for r in done if r["band"] == b]
        if not d:
            continue
        err = [abs(r["estimate"]["theta"] - r["theta"]) for r in d]
        lvl = [abs(r["estimate"]["level"] - r["true_level"]) for r in d]
        off = [r for r in d if abs(r["theta"] - BANDS[b]["bar"]) >= 1.0]
        by_band[b] = {
            "completed": len(d), "budget": d[0]["budget"],
            "mean_minutes": round(statistics.mean(r["minutes"] for r in d), 1),
            "max_minutes": max(r["minutes"] for r in d),
            "within_budget_pct": _pct(sum(r["minutes"] <= r["budget"] for r in d), len(d)),
            "within_budget_grace_pct": _pct(sum(r["minutes"] <= r["budget"] + CONFIG["budget"]["hard_grace_min"]
                                                for r in d), len(d)),
            "late_starts": sum(1 for r in d for x in r["records"] if x["section"] in SCORED
                               and x["t0"] >= r["budget"] + CONFIG["budget"]["hard_grace_min"]),
            "wrap_skipped_pct": _pct(sum(r["by_section"]["WRAP_UP"] == 0 for r in d), len(d)),
            "mean_questions": round(statistics.mean(r["questions"] for r in d), 1),
            "mean_by_section": {s: round(statistics.mean(r["by_section"][s] for r in d), 2) for s in SECTION_ORDER},
            "theta_mae": round(statistics.mean(err), 3),
            "level_exact_pct": _pct(sum(x == 0 for x in lvl), len(d)),
            "level_within1_pct": _pct(sum(x <= 1 for x in lvl), len(d)),
            "off_band_n": len(off),
            "off_band_mae": round(statistics.mean(abs(r["estimate"]["theta"] - r["theta"]) for r in off), 3) if off else None,
            "band_only_mae": round(statistics.mean(abs(BANDS[b]["bar"] - r["theta"]) for r in d), 3),
            "targeting_error": _targeting(d), "off_band_targeting_error": _targeting(off),
            "conceptual_weak_or_none_pct": _pct(sum(x["grade"] in ("weak", "no_answer") for r in d for x in r["records"]
                                                    if x["type"] == "conceptual"),
                                                sum(x["type"] == "conceptual" for r in d for x in r["records"])),
            "coverage_mean": round(statistics.mean(r["coverage"] for r in d), 3),
            "must_cover_pct": _pct(sum(r["must_cover_hit"] for r in d), len(d)),
            "system_design_pct": _pct(sum(any(s["level"] == 5 for s in r["scenarios"]) for r in d
                                          if "early_stop_P7" not in r["flags"]),
                                      sum("early_stop_P7" not in r["flags"] for r in d)),
            "early_stop_pct": _pct(sum("early_stop_P7" in r["flags"] for r in d), len(d)),
            "fallback_mean": round(statistics.mean(r["fallbacks"] for r in d), 2),
        }
    out["by_band"] = by_band
    truth = [r for r in done if r["theta"] < BANDS[r["band"]]["bar"] - 1.0]
    flagged = [r for r in done if "below_band" in r["flags"]]
    tp = sum(1 for r in flagged if r["theta"] < BANDS[r["band"]]["bar"] - 1.0)
    out["below_band_flag"] = {"flagged": len(flagged), "truly_below": len(truth),
                              "precision_pct": _pct(tp, len(flagged)), "recall_pct": _pct(tp, len(truth))}
    out["repeated_questions"] = sum(len(r["records"]) - len({(x["qid"], x["stage"]) for x in r["records"]}) for r in rows)
    used = set()
    for r in rows:
        used.update(tuple(u) for u in r["transitions_used"])
    out["transition_rows_used"] = {"macro": sum(1 for m, _ in used if m == "macro"), "macro_total": len(MACRO_TRANSITIONS),
                                   "turn": sum(1 for m, _ in used if m == "turn"), "turn_total": len(TURN_TRANSITIONS)}
    out["unused_rows"] = [f"{MACRO_TRANSITIONS[i].src} --{MACRO_TRANSITIONS[i].event}--> {MACRO_TRANSITIONS[i].dst}"
                          if m == "macro" else f"turn {TURN_TRANSITIONS[i].src} --{TURN_TRANSITIONS[i].event}-->"
                          for m, i in sorted({("macro", i) for i in range(len(MACRO_TRANSITIONS))}
                                             | {("turn", i) for i in range(len(TURN_TRANSITIONS))}) if (m, i) not in used]
    exposure = {}
    for r in done:
        for x in r["records"]:
            if x["type"] == "conceptual":
                exposure.setdefault((r["role"], r["band"]), {}).setdefault(x["qid"], 0)
                exposure[(r["role"], r["band"])][x["qid"]] += 1
    cells = {k: max(v.values()) / sum(1 for r in done if (r["role"], r["band"]) == k) for k, v in exposure.items()}
    out["max_conceptual_exposure_pct"] = round(100 * max(cells.values()), 1) if cells else None
    return out


def validate(h, sources, per_cell=None):
    """600 interviews with interrupts (state machine, time, coverage), then the same population
    without interrupts, adaptive vs fixed-form, to measure what the staircase adds."""
    full = simulate_population(h, sources, per_cell, adaptive=True, events=True)
    clean_a = simulate_population(h, sources, per_cell, adaptive=True, events=False)
    clean_f = simulate_population(h, sources, per_cell, adaptive=False, events=False)
    s_full, s_a, s_f = summarize(full), summarize(clean_a), summarize(clean_f)
    comparison = {}
    for b in BANDS:
        a, f = s_a["by_band"][b], s_f["by_band"][b]
        comparison[b] = {"adaptive_mae": a["theta_mae"], "fixed_mae": f["theta_mae"], "band_only_mae": a["band_only_mae"],
                         "adaptive_within1_pct": a["level_within1_pct"], "fixed_within1_pct": f["level_within1_pct"],
                         "adaptive_exact_pct": a["level_exact_pct"], "fixed_exact_pct": f["level_exact_pct"],
                         "adaptive_off_band_mae": a["off_band_mae"], "fixed_off_band_mae": f["off_band_mae"],
                         "adaptive_targeting": a["targeting_error"], "fixed_targeting": f["targeting_error"],
                         "adaptive_off_band_targeting": a["off_band_targeting_error"],
                         "fixed_off_band_targeting": f["off_band_targeting_error"],
                         "adaptive_weak_or_none_pct": a["conceptual_weak_or_none_pct"],
                         "fixed_weak_or_none_pct": f["conceptual_weak_or_none_pct"],
                         "off_band_n": a["off_band_n"]}
    ids = [r["plan_id"] for r in full[:15]]
    rerun = {r["plan_id"]: trace_hash(r) for r in simulate_population(h, sources, 1, True, True)}
    first = {r["plan_id"]: trace_hash(r) for r in full if r["plan_id"].endswith("|0")}
    deterministic = all(rerun[k] == first[k] for k in rerun)
    checks = [
        ("V1", "every session ends in a terminal state", all(r["terminal_state"] in TERMINAL for r in full)),
        ("V2", "no illegal transition was raised", True),
        ("V3", "no question asked twice in a session", s_full["repeated_questions"] == 0),
        ("V4", "every transition row (macro and turn) exercised", not s_full["unused_rows"]),
        ("V5", "no scored item starts after budget + 5 min grace",
         all(v["late_starts"] == 0 for v in s_full["by_band"].values())),
        ("V6", "must-cover domains reached in >= 95% of completed interviews",
         all(v["must_cover_pct"] >= 95 for v in s_full["by_band"].values())),
        ("V7", "every completed senior interview without an early stop includes an L5 system design",
         s_full["by_band"]["senior"]["system_design_pct"] == 100.0),
        ("V8", "for off-band candidates, adaptive questions sit closer to the true level than the fixed form",
         all(comparison[b]["adaptive_off_band_targeting"] < comparison[b]["fixed_off_band_targeting"] for b in BANDS)),
        ("V9", "level within one step for >= 90% of clean interviews",
         all(s_a["by_band"][b]["level_within1_pct"] >= 90 for b in BANDS)),
        ("V10", "same seed -> identical trace (determinism)", deterministic),
    ]
    return {"population": {"roles": len(ROLES), "bands": len(BANDS), "per_cell": per_cell or CONFIG["validation"]["per_cell"],
                           "theta": "band bar + N(0, 1.0), clipped to 0.2-5.8; per-domain offset N(0, 0.35)",
                           "interrupts": "consent 1%, device 4%, disconnect 8% (+1.2% long), break 3%, integrity 3% low / "
                                         "1.5% high, withdraw 1%, human 0.5%, clarify 5% and silence 3% per question"},
            "with_interrupts": s_full, "adaptive_clean": s_a, "fixed_clean": s_f, "adaptive_vs_fixed": comparison,
            "checks": [{"id": i, "check": c, "passed": bool(ok)} for i, c, ok in checks],
            "passed": all(ok for _, _, ok in checks), "sample_ids": ids}


# ---------------------------------------------------------------------------
# 14) Demo data: requisitions, resumes, the Day 45 handover
# ---------------------------------------------------------------------------
DEMO_REQUISITIONS = [
    ("REQ-T01", "MERN Stack Developer", "React, Node.js, Express, MongoDB, REST APIs, Git"),
    ("REQ-T02", "Senior Java Engineer (Spring Boot, Microservices)", "Java 17, Spring Boot, Kafka, PostgreSQL, Docker"),
    ("REQ-T03", "Site Reliability Engineer", "Kubernetes, Terraform, AWS, Prometheus, Linux, GitHub Actions"),
    ("REQ-DA-01", "Data Analyst", "SQL, Python, pandas, Power BI, A/B testing, statistics"),
    ("REQ-T05", "UI Developer", "React, TypeScript, CSS, Next.js, accessibility"),
    ("REQ-T06", "Full Stack Engineer", "Java, Spring Boot, React, SQL"),
]
DEMO_CANDIDATES = [
    {"id": "T01", "requisition": "REQ-T01", "theta": 2.3, "seed": 11,
     "resume": "Experience\nJunior Web Developer, Pixel Labs | Feb 2025 - Present\n"
               "Web Development Intern, CodeCraft | Jun 2024 - Jan 2025\n"
               "Skills: React, Node.js, Express, MongoDB, JavaScript, Git",
     "shows": "junior on 2.08 relevant years (the internship counts half); moves between L1 and L3",
     "script": {}},
    {"id": "T02", "requisition": "REQ-T02", "theta": 3.0, "seed": 12,
     "resume": "Experience\nSoftware Engineer, FinServe | Mar 2019 - Jun 2021\nJava Developer, Kite Systems | Jul 2021 - Present\n"
               "Skills: Java, Spring Boot, Hibernate, PostgreSQL, Kafka, Docker, multithreading",
     "shows": "senior on 7.67 years but answers between L3 and L4: steps down to L3 (P4), the first scenario "
              "starts at L3 and the L5 system design is still asked (S2)",
     "script": {4: "clarify"}},
    {"id": "T03", "requisition": "REQ-T03", "theta": 4.2, "seed": 13,
     "resume": "Experience\nSystem Administrator, NetCore | Jun 2019 - May 2022\nDevOps Engineer, CloudNine | Jun 2023 - Present\n"
               "Skills: Linux, Bash, Jenkins, Docker, Kubernetes, Terraform, AWS, Prometheus, Grafana",
     "shows": "6.42 years in total, 4.92 relevant: mid at the boundary, window stretched to L5; strong answers "
              "push the target to L5 (containers has no L5, so the nearest L4 is asked); flagged above band; "
              "a disconnect re-asks the question; a low integrity signal is logged",
     "script": {6: "disconnect", 9: "integrity_low"}},
    {"id": "T04", "requisition": "REQ-DA-01", "theta": 3.1, "seed": 14,
     "resume": "Experience\nSales Executive, RetailCo | Jan 2016 - Dec 2021\nData Analyst, ShopSmart | Jan 2023 - Present\n"
               "Skills: SQL, Python, pandas, Power BI, Excel, statistics, A/B testing",
     "shows": "career switcher: 9.83 years in total, 3.83 relevant -> mid, not senior", "script": {}},
    {"id": "T05", "requisition": "REQ-T05", "theta": 1.4, "seed": 15,
     "resume": "Experience\nFrontend Intern, Brightside Apps | Jan 2026 - Jun 2026\nSkills: HTML, CSS, JavaScript, React, TypeScript",
     "shows": "fresher: 0.25 relevant years; weak at L2, steps down to L1 (P4) and climbs back; one nudge",
     "script": {3: "silence"}},
]
PROGRESSION_DEMO = [("P-weak", 2.0), ("P-onband", 3.0), ("P-strong", 4.4)]     # java_backend, 4 yrs (mid)


def day45_entry(sources, h):
    """Candidates the Day 45 HR round handed over: only 'Advance' on a technical requisition is
    scheduled for the technical round; the rest wait for the person who decides."""
    hv = sources.day45
    if not hv:
        return {"used": False, "rows": []}
    reqs = hv["demo_dataset"]["requisitions"]
    cands = {c["session"]: c for c in hv["demo_dataset"]["candidates"]}
    rows = []
    for sid, res in sorted(hv["demo_results"]["candidates"].items()):
        c = cands[sid]
        req = reqs[c["requisition"]]
        dec = res["scorecard"]["decision"]["recommendation"]
        row = {"session": sid, "requisition": c["requisition"], "title": req["title"], "type": req["type"],
               "hr_recommendation": dec, "years": c["profile"]["experience_years"]}
        if req["type"] != "technical":
            row["status"] = "no technical round (non-technical requisition)"
        elif dec != "Advance":
            row["status"] = f"waiting: HR round says '{dec}'; a person decides first"
        else:
            jd = dict((r[0], r[2]) for r in DEMO_REQUISITIONS).get(c["requisition"], req["title"])
            rr = resolve_role(req["title"], jd, sources)
            if rr["role"] is None:
                row["status"] = "no matching role template; a recruiter chooses the role"
                rows.append(row)
                continue
            plan = plan_interview(rr["role"], float(c["profile"]["experience_years"]), sources, weights=rr["weights"],
                                  skills=rr["skills"], years_source="Day 45 profile (stated, assumed relevant)",
                                  requisition={"band": req.get("band")}, plan_id=f"{sid}-tech")
            row.update({"status": "scheduled", "role": rr["role"], "band": plan.band, "window": plan.window,
                        "budget": plan.budget, "plan": plan.to_dict()})
        rows.append(row)
    return {"used": True, "rows": rows}


def demo_sessions(h, sources):
    reqs = {r[0]: r for r in DEMO_REQUISITIONS}
    out = []
    for c in DEMO_CANDIDATES:
        _, title, jd = reqs[c["requisition"]]
        rr = resolve_role(title, jd, sources)
        if rr["role"] is None:
            raise SetupError(f"demo requisition {c['requisition']} matches no role template")
        ex = effective_experience(c["resume"], rr["role"], sources)
        plan = plan_interview(rr["role"], ex["relevant_years"], sources, weights=rr["weights"], skills=ex["skills"],
                              years_source="resume (Day 10 parser), role-relevant", plan_id=f"{c['id']}-tech")
        cand = SimCandidate(c["id"], c["theta"], seed=c["seed"], script=c["script"], p_clarify=0.0, p_silence=0.0)
        res = TechnicalInterviewSession(plan, h, cand, seed=c["id"]).run()
        out.append({"id": c["id"], "requisition": c["requisition"], "title": title, "shows": c["shows"],
                    "theta": c["theta"], "resolution": {k: rr[k] for k in ("role", "confidence", "weights", "added_domains")},
                    "experience": ex, "plan": plan.to_dict(), "session": res, "trace_sha": trace_hash(res)})
    return out


def progression_demo(h, sources):
    out = []
    for pid, theta in PROGRESSION_DEMO:
        plan = plan_interview("java_backend", 4.0, sources, plan_id=pid)
        cand = SimCandidate(pid, theta, seed=pid, p_clarify=0.0, p_silence=0.0)
        res = TechnicalInterviewSession(plan, h, cand, seed="progression").run()
        out.append({"id": pid, "theta": theta, "true_level": _true_level(theta), "session": res})
    return out


# ---------------------------------------------------------------------------
# 15) Self-tests
# ---------------------------------------------------------------------------
STRONG_CLOSURE = ("A closure is an inner function that keeps access to the variables of its enclosing scope even "
                  "after the outer function has returned, because of lexical scope. I use it for private state, for "
                  "example a counter factory, and for callbacks and memoization.")
SHALLOW_CLOSURE = "It is a function inside another function."


def selftest(h, sources, verbose=True):
    res = []

    def check(name, cond, detail=""):
        res.append({"test": name, "passed": bool(cond), "detail": detail})
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    bands = [(0, "junior"), (2.9, "junior"), (3.0, "mid"), (4.99, "mid"), (5.0, "senior"), (12, "senior")]
    check("band edges 0/2.9/3/4.99/5/12", all(experience_band(y)["band"] == b for y, b in bands))
    check("boundary stretch 2.6 -> L1-L4, 4.6 -> L2-L5",
          experience_band(2.6)["window"] == [1, 4] and experience_band(4.6)["window"] == [2, 5])
    issues = h.validate()
    check("question hierarchy validates", not issues, "; ".join(issues[:3]))
    fsm = validate_fsm()
    check("state machine validates", fsm["ok"], "; ".join(fsm["issues"][:3]))
    a = allocate(band_weights("mern_fullstack", "senior"), 3, ROLES["mern_fullstack"]["must_cover"])
    check("allocation keeps must-cover domains", sum(a.values()) == 3 and all(d in a for d in ROLES["mern_fullstack"]["must_cover"]),
          str(a))
    q = h.questions["JS-201"]
    s, w, n = (keypoint_signal(t, q.key_points).grade for t in (STRONG_CLOSURE, SHALLOW_CLOSURE, "I don't know"))
    check("key-point signal orders strong > weak > no answer", (s, w, n) == ("strong", "weak", "no_answer"), f"{s}/{w}/{n}")
    expect = {"MERN Stack Developer": "mern_fullstack", "Senior Java Engineer (Spring Boot, Microservices)": "java_backend",
              "Site Reliability Engineer": "devops_engineer", "Data Analyst": "data_analyst", "UI Developer": "frontend_react",
              "Full Stack Engineer": "java_backend"}
    got = {r[1]: resolve_role(r[1], r[2], sources)["role"] for r in DEMO_REQUISITIONS}
    check("role resolver on 6 requisitions", got == expect, str({k: v for k, v in got.items() if expect[k] != v}))
    check("unmatched job title is not forced into a role", resolve_role("Pastry Chef", "", sources)["role"] is None)
    ex = effective_experience(DEMO_CANDIDATES[3]["resume"], "data_analyst", sources)
    check("career switcher: relevant 3.83 of 9.83 years", ex["relevant_years"] == 3.83 and ex["total_years"] == 9.83,
          f"{ex['relevant_years']} of {ex['total_years']}")
    ex = effective_experience("Data Engineer, Beta Systems | Jan 2020 - May 2022\nDeveloper, Acme | Jun 2019 - Dec 2019\n"
                              "Developer, Later Co | Nov 2026 - Present\nDeveloper, Typo Co | May 2022 - Jan 2020",
                              "data_analyst", sources)
    months = [j["months"] for j in ex["jobs"]]
    check("both end months count: Jan 2020 - May 2022 is 29, Dec -> Jan leaves no gap, none after AS_OF or reversed",
          months == [29, 7, 0, 0] and ex["total_years"] == 3.0, f"{months} months, {ex['total_years']} yrs")
    fb = [(t, c) for t, c, _, _ in _parse_roles_fallback(
        "Camp Counsellor, Camp | Summer 2019 - Aug 2019\nDeveloper, Zero | Jan 0000 - Present\n"
        "Sr. Data Engineer, McDonald's | Jan 2020 - Present\nC++ Developer, Acme 2 | Mar 2021 - Jun 2021")]
    check("fallback parser skips non-dates, keeps digits and punctuation",
          fb == [("Sr. Data Engineer", "McDonald's"), ("C++ Developer", "Acme 2")], str(fb))
    plan = plan_interview("java_backend", 4.0, sources)
    r1 = TechnicalInterviewSession(plan, h, SimCandidate("x", 3.0, seed=1, script={5: "disconnect"}), seed="x").run()
    r2 = TechnicalInterviewSession(plan, h, SimCandidate("x", 3.0, seed=1, script={5: "disconnect"}), seed="x").run()
    check("deterministic session with a disconnect", trace_hash(r1) == trace_hash(r2) and r1["terminal_state"] == "COMPLETED")
    fsm2 = InterviewFSM()
    try:
        fsm2.fire("answer_received")
        ok = False
    except IllegalTransition:
        ok = True
    check("illegal event is rejected", ok)
    sen = [TechnicalInterviewSession(plan_interview("devops_engineer", 8, sources), h,
                                     SimCandidate("y", th, seed=k), seed=f"y{k}").run() for k, th in enumerate((2.5, 3.5, 4.5))]
    check("senior interviews end with the L5 system design (S2)",
          all(any(s["level"] == 5 for s in r["scenarios"]) for r in sen if "early_stop_P7" not in r["flags"]))
    return res


# ---------------------------------------------------------------------------
# 16) Document and CLI
# ---------------------------------------------------------------------------
def build_document(h, sources, per_cell=None):
    v = validate(h, sources, per_cell)
    tests = selftest(h, sources, verbose=False)
    plans = []
    for rid in ROLES:
        for years in (1.5, 4.0, 7.0):
            p = plan_interview(rid, years, sources, plan_id=f"{rid}@{years}")
            plans.append({k: getattr(p, k) for k in ("plan_id", "role", "band", "years", "window", "start_level", "weights",
                                                     "allocation", "sequence", "quota", "minutes", "budget", "deadlines")})
    budgets = {b: {"planned_minutes": planned_minutes(b), "budget": plan_interview("java_backend", BANDS[b]["years"][0] + 0.1,
                                                                                  sources).budget} for b in BANDS}
    return {
        "schema": SCHEMA_ID, "version": VERSION, "as_of": AS_OF.isoformat(), "sources": sources.status,
        "blueprint": {
            "objective": "Design a scalable AI system that conducts role-based technical interviews.",
            "components": [{"component": c, "implemented_by": i, "responsibility": r} for c, i, r in COMPONENTS],
            "pipeline": ["HR round handover (Day 45)", "role resolver", "candidate profiler", "experience logic", "planner",
                         "flow controller (FSM) + selector + progression", "evidence -> technical scoring (Day 47)"],
            "structure": [{"section": s, **SECTIONS[s]} for s in SECTION_ORDER],
            "levels": {str(k): v for k, v in LEVELS.items()},
            "bands": {b: {**BANDS[b], **budgets[b]} for b in BANDS},
            "experience_logic": {"edges": CONFIG["band_edges"], "boundary_years": CONFIG["boundary_years"],
                                 "relevance": CONFIG["relevance"], "rule": experience_band.__doc__.strip()},
            "progression_rules": PROGRESSION_RULES, "time_model": {"minutes": CONFIG["minutes"],
                                                                   "stages_for_level": CONFIG["stages_for_level"],
                                                                   "budget": CONFIG["budget"]},
            "limits": CONFIG["limits"],
            "interfaces": {
                "answer_signal": {"grade": list(GRADES), "coverage": "0-1 share of key points (text answers)",
                                  "matched": "key-point labels", "source": "provisional_keypoint | simulated | day47"},
                "evidence_record": ["seq", "t", "section", "qid", "type", "domain", "topic", "skill", "level", "stage",
                                    "grade", "probe {kind, level, grade}", "rule", "next_level", "selection"],
                "hooks": {"day47": "AnswerSignal producer + consumes evidence records and the level estimate",
                          "day48": "behavior_note event (logged)", "day49": "integrity_alert event (high -> ESCALATED)"}},
        },
        "role_domain_map": {
            "roles": ROLES, "skill_domains": {d: {"name": s["name"], "skills": s["skills"]} for d, s in DOMAINS.items()},
            "weights_by_band": {rid: {b: band_weights(rid, b) for b in BANDS} for rid in ROLES},
            "resolver_examples": [resolve_role(t, jd, sources) | {"requisition": rq} for rq, t, jd in DEMO_REQUISITIONS],
        },
        "question_hierarchy": {"stats": h.stats(), "coverage": h.coverage(), "validation_issues": h.validate(),
                               "role_trees": {rid: h.tree(rid) for rid in ROLES}, **h.export()},
        "interview_flow": {
            "states": STATES, "turn_states": TURN_STATES, "events": EVENTS,
            "groups": {k: list(v) for k, v in GROUPS.items()},
            "guards": {k: g[0] for k, g in GUARDS.items()},
            "macro_transitions": [t.__dict__ for t in MACRO_TRANSITIONS],
            "turn_transitions": [t.__dict__ for t in TURN_TRANSITIONS], "check": validate_fsm()},
        "sample_plans": plans,
        "technical_round_entry": day45_entry(sources, h),
        "demo_sessions": demo_sessions(h, sources),
        "progression_demo": progression_demo(h, sources),
        "validation": v,
        "selftest": tests,
    }


def describe_plan(p):
    lines = [f"Plan {p.plan_id}: {p.role_title}, {BANDS[p.band]['name']} ({p.years} yrs, {p.years_source})",
             f"  levels L{p.window[0]}-L{p.window[1]}, start L{p.start_level}; budget {p.budget} min"]
    for s in SECTION_ORDER:
        lines.append(f"  {SECTIONS[s]['name']:<28} {p.quota[s]} item(s)  {p.minutes[s]:5.1f} min  (ends by {p.deadlines[s]:.1f})")
    lines.append("  weights: " + ", ".join(f"{d} {w:.2f}" for d, w in p.weights.items()))
    lines.append("  conceptual order: " + " -> ".join(p.sequence))
    lines.append("  experience skills: " + ", ".join(p.experience_skills))
    lines += ["  note: " + n for n in p.notes]
    return "\n".join(lines)


def print_session(res, out=print):
    out(f"Session {res['plan_id']}: {res['terminal_state']} in {res['minutes']} min (budget {res['budget']}), "
        f"{res['questions']} items, {res['probes']} probes")
    for r in res["records"]:
        pr = f"  probe {r['probe']['kind']}: {r['probe']['grade']}" if "probe" in r else ""
        st = f" stage {r['stage'] + 1}" if r["stage"] is not None else ""
        out(f"  {r['seq']:>2} {r['section']:<12} {r['qid']:<10}{st:<9} L{r['level']}  {r['grade']:<9} "
            f"{r.get('rule', ''):<3}{pr}")
    e = res["estimate"]
    out(f"  level estimate {e['theta']} (L{e['level']}), 80% interval {e['interval80']}; flags: {res['flags'] or 'none'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Day 46 technical interview blueprint, question hierarchy and flow")
    ap.add_argument("--root", help="project folder (holds parsers/ and data/)")
    ap.add_argument("--json", default=None, help=f"output file (default: data/interview_ai_data/day_46/{OUT_FILE})")
    ap.add_argument("--plan", metavar="ROLE")
    ap.add_argument("--simulate", metavar="ROLE")
    ap.add_argument("--interview", metavar="ROLE", help="run an interview at the console")
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--theta", type=float, default=None, help="simulated ability 0-6 (default: the band's bar)")
    ap.add_argument("--seed", default="cli")
    ap.add_argument("--resolve", metavar="TITLE")
    ap.add_argument("--jd", default="")
    ap.add_argument("--bank", metavar="DOMAIN")
    ap.add_argument("--validate", type=int, metavar="N", help="validation with N interviews per role x band (40 is the standard; below ~40 the "
                         "coverage checks V4 and V6 can fail on sample size alone)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    for name in ("plan", "simulate", "interview"):
        rid = getattr(a, name)
        if rid and rid not in ROLES:
            print(f"unknown role {rid}; choose from {', '.join(ROLES)}")
            return 2
    if not 0.0 <= a.years <= 60.0:                   # also rejects nan
        print("--years must be between 0 and 60 (role-relevant years)")
        return 2
    if a.theta is not None and not (0.0 <= a.theta <= 6.0):
        print("--theta must be between 0 and 6 (L1-L5 ability scale)")
        return 2
    if a.validate is not None and a.validate < 1:
        print("--validate needs N >= 1 interviews per role x band")
        return 2
    sources = Sources(a.root)
    h = QuestionHierarchy()
    if a.selftest:
        res = selftest(h, sources)
        return 0 if all(r["passed"] for r in res) else 1
    if a.resolve:
        print(json.dumps(resolve_role(a.resolve, a.jd, sources), indent=2))
        return 0
    if a.bank:
        if a.bank not in DOMAINS:
            print(f"unknown domain; choose from {', '.join(DOMAINS)}")
            return 2
        for t, (name, pre) in DOMAINS[a.bank]["topics"].items():
            print(f"{t} - {name}" + (f"  (needs {', '.join(pre)})" if pre else ""))
            for q in sorted((q for q in h.questions.values() if q.topic == t), key=lambda q: q.level):
                print(f"   L{q.level} {q.qid}: {q.text}")
        return 0
    if a.plan:
        print(describe_plan(plan_interview(a.plan, a.years, sources)))
        return 0
    if a.simulate or a.interview:
        rid = a.simulate or a.interview
        plan = plan_interview(rid, a.years, sources)
        print(describe_plan(plan))
        if a.interview:
            print("\nAnswer in a few sentences. Commands: /repeat /skip /pause /quit (empty line = silence)\n")
            cand = ConsoleCandidate()
            res = TechnicalInterviewSession(plan, h, cand, seed=a.seed, say=print).run()
        else:
            theta = a.theta if a.theta is not None else plan.bar
            res = TechnicalInterviewSession(plan, h, SimCandidate("cli", theta, seed=a.seed), seed=a.seed).run()
        print()
        print_session(res)
        return 0
    if a.validate is not None:
        v = validate(h, sources, a.validate)
        for c in v["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']} {c['check']}")
        print(json.dumps(v["adaptive_vs_fixed"], indent=1))
        return 0 if v["passed"] else 1
    doc = build_document(h, sources)
    out = a.json or os.path.join(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "interview_ai_data", "day_46"), OUT_FILE)
    try:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
    except OSError as exc:
        raise SetupError(f"cannot write {out}: {exc}") from exc
    st, v = doc["question_hierarchy"]["stats"], doc["validation"]
    print(f"Day 46 technical interview blueprint {VERSION} -> {out}")
    print(f"  hierarchy: {st['roles']} roles, {st['domains']} domains, {st['topics']} topics, "
          f"{st['questions']['conceptual']} conceptual + {st['questions']['scenario']} scenario + "
          f"{st['questions']['experience']} experience items")
    print(f"  flow: {doc['interview_flow']['check']['macro_states']} states, "
          f"{len(MACRO_TRANSITIONS) + len(TURN_TRANSITIONS)} transitions, check {'ok' if doc['interview_flow']['check']['ok'] else 'FAILED'}")
    print(f"  validation: {sum(c['passed'] for c in v['checks'])}/{len(v['checks'])} checks on "
          f"{v['with_interrupts']['sessions']} interviews; self-tests "
          f"{sum(t['passed'] for t in doc['selftest'])}/{len(doc['selftest'])}")
    print("  sources: " + ", ".join(f"{k} {'used' if s['used'] else 'fallback'}" for k, s in doc["sources"].items()))
    return 0 if v["passed"] and all(t["passed"] for t in doc["selftest"]) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SetupError as exc:
        print(f"setup error: {exc}")
        sys.exit(2)
