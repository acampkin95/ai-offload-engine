"""
Prompt Pre-Submission Processor v0.2
=====================================
Improve prompts before API submission for better results.

Features:
1. Prompt Enhancement - Add structure and clarity
2. Context Optimization - Prune irrelevant context
3. Template Injection - Apply task-specific templates
4. Auto-completion - Complete partial prompts
5. Quality Scoring - Rate prompt quality before submission
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

__all__ = [
    "PromptProcessor",
    "ProcessorConfig",
    "PromptEnhancer",
    "ContextPruner",
    "TemplateEngine",
    "QualityScorer",
    "ProcessingResult",
    "get_processor",
]

logger = logging.getLogger(__name__)


class PromptQuality(str, Enum):
    """Prompt quality levels"""
    POOR = "poor"          # Likely to get bad results
    FAIR = "fair"          # May work but could be better
    GOOD = "good"          # Well-formed prompt
    EXCELLENT = "excellent"  # Optimally structured


# =============================================================================
# PROMPT TEMPLATES
# =============================================================================

class PromptTemplates:
    """Task-specific prompt templates"""
    
    TEMPLATES: Dict[str, str] = {
        # Coding tasks
        "code_generation": """## Task
{task_description}

## Requirements
{requirements}

## Context
{context}

## Constraints
- Language: {language}
- Framework: {framework}
- Style: {style}

## Expected Output
Provide complete, working code with:
- Clear comments
- Error handling
- Type hints (if applicable)
""",
        
        "code_review": """## Code Review Request

### Code to Review
```{language}
{code}
```

### Review Focus Areas
{focus_areas}

### Context
{context}

### Expected Review Output
1. **Security Issues** - Any vulnerabilities or concerns
2. **Performance** - Optimization opportunities
3. **Code Quality** - Readability, maintainability
4. **Best Practices** - Adherence to standards
5. **Suggestions** - Specific improvements with examples
""",
        
        "debugging": """## Debugging Request

### Problem Description
{problem}

### Error Message/Behavior
```
{error}
```

### Relevant Code
```{language}
{code}
```

### What I've Tried
{attempted_solutions}

### Environment
- Language: {language}
- Version: {version}
- OS: {os}
""",
        
        # Research tasks
        "research": """## Research Request

### Topic
{topic}

### Specific Questions
{questions}

### Scope
{scope}

### Required Depth
{depth}

### Output Format
{format}
""",
        
        # Planning tasks
        "architecture": """## Architecture Design Request

### System Overview
{overview}

### Requirements
#### Functional
{functional_requirements}

#### Non-Functional
{non_functional_requirements}

### Constraints
{constraints}

### Expected Output
1. High-level architecture diagram (ASCII/Mermaid)
2. Component breakdown
3. Data flow description
4. Technology recommendations
5. Trade-off analysis
""",
        
        # Documentation tasks
        "documentation": """## Documentation Request

### Subject
{subject}

### Documentation Type
{doc_type}

### Target Audience
{audience}

### Content Requirements
{requirements}

### Style Guide
{style_guide}
""",
    }
    
    @classmethod
    def get_template(cls, task_type: str) -> Optional[str]:
        """Get template for task type"""
        return cls.TEMPLATES.get(task_type)
    
    @classmethod
    def list_templates(cls) -> List[str]:
        """List available templates"""
        return list(cls.TEMPLATES.keys())


# =============================================================================
# CONTEXT PRUNER
# =============================================================================

class ContextPruner:
    """
    Prune irrelevant context to focus the prompt.
    
    Strategies:
    - Remove boilerplate code
    - Extract relevant sections
    - Summarize large contexts
    - Remove duplicate information
    """
    
    # Patterns to remove (boilerplate)
    BOILERPLATE_PATTERNS: List[str] = [
        r"# Copyright.*?\n",
        r"# License.*?\n",
        r"# Author.*?\n",
        r"/\*\*?\s*\n(\s*\*.*?\n)*\s*\*/",  # Block comments
        r"import\s+[\w.]+\s*\n",  # Import statements (group them)
    ]
    
    # Keywords indicating relevance
    RELEVANCE_KEYWORDS: Dict[str, List[str]] = {
        "error": ["error", "exception", "fail", "crash", "bug"],
        "security": ["auth", "password", "token", "secret", "encrypt"],
        "performance": ["slow", "optimize", "cache", "memory", "cpu"],
        "database": ["sql", "query", "database", "table", "model"],
    }
    
    def __init__(self, max_context_tokens: int = 8000):
        self.max_context_tokens = max_context_tokens
    
    def prune(
        self,
        context: str,
        focus_keywords: Optional[List[str]] = None,
        preserve_code_blocks: bool = True,
    ) -> Tuple[str, List[str]]:
        """
        Prune context to relevant parts.
        
        Returns (pruned_context, changes_made).
        """
        changes = []
        pruned = context
        
        # Preserve code blocks
        code_blocks: List[str] = []
        if preserve_code_blocks:
            pattern = r"```[\s\S]*?```"
            code_blocks = re.findall(pattern, pruned)
            for i, block in enumerate(code_blocks):
                pruned = pruned.replace(block, f"__PRESERVED_{i}__")
        
        # Remove boilerplate
        for pattern in self.BOILERPLATE_PATTERNS:
            if re.search(pattern, pruned):
                pruned = re.sub(pattern, "", pruned)
                changes.append("removed_boilerplate")
        
        # Focus on relevant sections
        if focus_keywords:
            pruned = self._extract_relevant(pruned, focus_keywords)
            changes.append("extracted_relevant")
        
        # Deduplicate lines
        lines = pruned.split("\n")
        seen = set()
        unique_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                unique_lines.append(line)
            elif not stripped:
                unique_lines.append(line)
        
        if len(unique_lines) < len(lines):
            pruned = "\n".join(unique_lines)
            changes.append("deduplicated")
        
        # Restore code blocks
        for i, block in enumerate(code_blocks):
            pruned = pruned.replace(f"__PRESERVED_{i}__", block)
        
        # Truncate if still too long
        tokens = len(pruned) // 4
        if tokens > self.max_context_tokens:
            pruned = self._smart_truncate(pruned, self.max_context_tokens)
            changes.append("truncated")
        
        return pruned, list(set(changes))
    
    def _extract_relevant(
        self,
        text: str,
        keywords: List[str],
    ) -> str:
        """Extract sections containing keywords"""
        paragraphs = re.split(r"\n\n+", text)
        relevant = []
        
        for para in paragraphs:
            para_lower = para.lower()
            if any(kw.lower() in para_lower for kw in keywords):
                relevant.append(para)
        
        if not relevant:
            return text  # Keep original if nothing matches
        
        return "\n\n".join(relevant)
    
    def _smart_truncate(self, text: str, max_tokens: int) -> str:
        """Truncate preserving structure"""
        max_chars = max_tokens * 4
        
        if len(text) <= max_chars:
            return text
        
        # Keep first and last portions
        first_portion = int(max_chars * 0.6)
        last_portion = int(max_chars * 0.3)
        
        first_part = text[:first_portion]
        last_part = text[-last_portion:]
        
        # Find natural boundaries
        first_end = first_part.rfind("\n\n")
        if first_end > first_portion * 0.8:
            first_part = first_part[:first_end]
        
        last_start = last_part.find("\n\n")
        if last_start > 0 and last_start < len(last_part) * 0.2:
            last_part = last_part[last_start:]
        
        return f"{first_part}\n\n[... context truncated ...]\n\n{last_part}"


# =============================================================================
# PROMPT ENHANCER
# =============================================================================

class PromptEnhancer:
    """
    Enhance prompts for better results.
    
    Improvements:
    - Add structure (headers, sections)
    - Clarify ambiguous requests
    - Add output format specifications
    - Include relevant constraints
    """
    
    # Enhancement rules
    ENHANCEMENTS: Dict[str, Dict[str, Any]] = {
        "add_output_format": {
            "triggers": ["create", "generate", "write", "make"],
            "addition": "\n\n## Expected Output Format\nProvide your response in a clear, structured format.",
        },
        "clarify_scope": {
            "triggers": ["help", "fix", "improve"],
            "addition": "\n\n## Scope\nFocus specifically on the issue described above.",
        },
        "request_reasoning": {
            "triggers": ["why", "explain", "analyze"],
            "addition": "\n\nProvide your reasoning step by step.",
        },
        "add_examples_request": {
            "triggers": ["how", "example", "show"],
            "addition": "\n\nInclude practical examples where helpful.",
        },
    }
    
    def enhance(
        self,
        prompt: str,
        task_type: Optional[str] = None,
        add_structure: bool = True,
        add_constraints: bool = True,
    ) -> Tuple[str, List[str]]:
        """
        Enhance prompt quality.
        
        Returns (enhanced_prompt, enhancements_applied).
        """
        enhanced = prompt
        applied = []
        
        # Add structure if missing
        if add_structure and not self._has_structure(prompt):
            enhanced = self._add_structure(enhanced, task_type)
            applied.append("added_structure")
        
        # Apply enhancement rules
        prompt_lower = prompt.lower()
        for name, rule in self.ENHANCEMENTS.items():
            triggers = rule["triggers"]
            if any(t in prompt_lower for t in triggers):
                if rule["addition"] not in enhanced:
                    enhanced += rule["addition"]
                    applied.append(name)
        
        # Add task-specific constraints
        if add_constraints and task_type:
            constraints = self._get_constraints(task_type)
            if constraints:
                enhanced += f"\n\n## Constraints\n{constraints}"
                applied.append("added_constraints")
        
        return enhanced, applied
    
    def _has_structure(self, prompt: str) -> bool:
        """Check if prompt already has structure"""
        structure_indicators = [
            r"^#+\s+",      # Markdown headers
            r"^\d+\.\s+",   # Numbered lists
            r"^[-*]\s+",    # Bullet points
            r"^##\s+",      # Section headers
        ]
        
        return any(re.search(p, prompt, re.MULTILINE) for p in structure_indicators)
    
    def _add_structure(
        self,
        prompt: str,
        task_type: Optional[str] = None,
    ) -> str:
        """Add basic structure to unstructured prompt"""
        # Detect if it's a question
        if prompt.strip().endswith("?"):
            return f"## Question\n{prompt}"
        
        # Add task header based on type
        if task_type:
            return f"## {task_type.replace('_', ' ').title()} Request\n\n{prompt}"
        
        # Generic structure
        return f"## Request\n{prompt}"
    
    def _get_constraints(self, task_type: str) -> str:
        """Get task-specific constraints"""
        constraints_map = {
            "code": "- Follow language best practices\n- Include error handling\n- Add comments for complex logic",
            "review": "- Be specific and constructive\n- Prioritize issues by severity\n- Provide fix suggestions",
            "research": "- Cite sources where applicable\n- Distinguish facts from opinions\n- Note any uncertainties",
            "architecture": "- Consider scalability\n- Address security concerns\n- Document trade-offs",
        }
        
        for key, constraints in constraints_map.items():
            if key in task_type.lower():
                return constraints
        
        return ""


# =============================================================================
# QUALITY SCORER
# =============================================================================

@dataclass
class QualityScore:
    """Detailed quality score"""
    overall: float  # 0-1
    level: PromptQuality
    
    # Component scores
    clarity: float = 0.0
    specificity: float = 0.0
    structure: float = 0.0
    context: float = 0.0
    actionability: float = 0.0
    
    # Issues found
    issues: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)


class QualityScorer:
    """
    Score prompt quality before submission.
    
    Evaluates:
    - Clarity - Is the request clear?
    - Specificity - Is it specific enough?
    - Structure - Is it well-organized?
    - Context - Is sufficient context provided?
    - Actionability - Can it be acted upon?
    """
    
    def score(self, prompt: str, context: Optional[str] = None) -> QualityScore:
        """Score prompt quality"""
        issues = []
        suggestions = []
        
        # Clarity (0-1)
        clarity = self._score_clarity(prompt)
        if clarity < 0.5:
            issues.append("Prompt may be unclear or ambiguous")
            suggestions.append("Add more specific details about what you need")
        
        # Specificity (0-1)
        specificity = self._score_specificity(prompt)
        if specificity < 0.5:
            issues.append("Request is too vague")
            suggestions.append("Include specific requirements or constraints")
        
        # Structure (0-1)
        structure = self._score_structure(prompt)
        if structure < 0.5 and len(prompt) > 500:
            issues.append("Long prompt lacks clear structure")
            suggestions.append("Consider adding headers or bullet points")
        
        # Context (0-1)
        context_score = self._score_context(prompt, context)
        if context_score < 0.5:
            issues.append("Insufficient context provided")
            suggestions.append("Add relevant background or examples")
        
        # Actionability (0-1)
        actionability = self._score_actionability(prompt)
        if actionability < 0.5:
            issues.append("Unclear what action is expected")
            suggestions.append("Specify the desired output format or action")
        
        # Calculate overall
        weights = {
            "clarity": 0.25,
            "specificity": 0.25,
            "structure": 0.15,
            "context": 0.15,
            "actionability": 0.20,
        }
        
        overall = (
            clarity * weights["clarity"] +
            specificity * weights["specificity"] +
            structure * weights["structure"] +
            context_score * weights["context"] +
            actionability * weights["actionability"]
        )
        
        # Determine level
        if overall >= 0.8:
            level = PromptQuality.EXCELLENT
        elif overall >= 0.6:
            level = PromptQuality.GOOD
        elif overall >= 0.4:
            level = PromptQuality.FAIR
        else:
            level = PromptQuality.POOR
        
        return QualityScore(
            overall=overall,
            level=level,
            clarity=clarity,
            specificity=specificity,
            structure=structure,
            context=context_score,
            actionability=actionability,
            issues=issues,
            suggestions=suggestions,
        )
    
    def _score_clarity(self, prompt: str) -> float:
        """Score prompt clarity"""
        score = 0.5  # Base score
        
        # Positive indicators
        if "?" in prompt:  # Has questions
            score += 0.1
        if any(w in prompt.lower() for w in ["please", "help", "need"]):
            score += 0.1
        if len(prompt.split()) > 10:  # Sufficient length
            score += 0.1
        
        # Negative indicators
        if prompt.count("...") > 2:  # Trailing off
            score -= 0.2
        if prompt.isupper():  # All caps
            score -= 0.2
        if len(prompt.split()) < 5:  # Too short
            score -= 0.2
        
        return max(0, min(1, score))
    
    def _score_specificity(self, prompt: str) -> float:
        """Score prompt specificity"""
        score = 0.5
        
        # Positive indicators
        specific_patterns = [
            r"\b\d+\b",  # Numbers
            r"\"[^\"]+\"",  # Quoted strings
            r"`[^`]+`",  # Code mentions
            r"\b(specifically|exactly|precisely)\b",
        ]
        for pattern in specific_patterns:
            if re.search(pattern, prompt, re.IGNORECASE):
                score += 0.1
        
        # Technical terms (indicates specificity)
        if re.search(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", prompt):  # CamelCase
            score += 0.1
        
        # Vague terms (negative)
        vague_terms = ["something", "stuff", "thing", "whatever", "etc"]
        for term in vague_terms:
            if term in prompt.lower():
                score -= 0.1
        
        return max(0, min(1, score))
    
    def _score_structure(self, prompt: str) -> float:
        """Score prompt structure"""
        score = 0.5
        
        # Positive indicators
        if re.search(r"^#+\s+", prompt, re.MULTILINE):  # Headers
            score += 0.2
        if re.search(r"^\d+\.\s+", prompt, re.MULTILINE):  # Numbered list
            score += 0.15
        if re.search(r"^[-*]\s+", prompt, re.MULTILINE):  # Bullets
            score += 0.1
        if "```" in prompt:  # Code blocks
            score += 0.1
        if "\n\n" in prompt:  # Paragraphs
            score += 0.1
        
        # Very short prompts get structure pass
        if len(prompt) < 200:
            score = max(score, 0.7)
        
        return max(0, min(1, score))
    
    def _score_context(self, prompt: str, context: Optional[str] = None) -> float:
        """Score context sufficiency"""
        score = 0.5
        
        # Check for embedded context
        context_indicators = [
            "because", "since", "given", "context",
            "background", "currently", "we have",
        ]
        for indicator in context_indicators:
            if indicator in prompt.lower():
                score += 0.1
        
        # Code context
        if "```" in prompt:
            score += 0.2
        
        # External context provided
        if context and len(context) > 100:
            score += 0.2
        
        return max(0, min(1, score))
    
    def _score_actionability(self, prompt: str) -> float:
        """Score how actionable the prompt is"""
        score = 0.5
        
        # Action verbs
        action_verbs = [
            "create", "write", "generate", "fix", "improve",
            "explain", "analyze", "review", "implement", "design",
            "build", "help", "show", "find", "search",
        ]
        
        prompt_lower = prompt.lower()
        verb_count = sum(1 for v in action_verbs if v in prompt_lower)
        score += min(0.3, verb_count * 0.1)
        
        # Output format specified
        output_indicators = ["output", "return", "format", "respond"]
        if any(ind in prompt_lower for ind in output_indicators):
            score += 0.15
        
        return max(0, min(1, score))


# =============================================================================
# TEMPLATE ENGINE
# =============================================================================

class TemplateEngine:
    """
    Apply templates to prompts.
    
    Features:
    - Variable injection
    - Default value handling
    - Template composition
    - Auto-template selection
    """
    
    def __init__(self):
        self.templates = PromptTemplates.TEMPLATES.copy()
        self.custom_templates: Dict[str, str] = {}
    
    def register_template(self, name: str, template: str) -> None:
        """Register a custom template"""
        self.custom_templates[name] = template
    
    def apply(
        self,
        template_name: str,
        variables: Dict[str, Any],
        strict: bool = False,
    ) -> Tuple[str, List[str]]:
        """
        Apply template with variables.
        
        Returns (rendered_prompt, missing_variables).
        """
        template = self.custom_templates.get(template_name) or self.templates.get(template_name)
        
        if not template:
            return "", [f"Template not found: {template_name}"]
        
        missing = []
        result = template
        
        # Find all placeholders
        placeholders = re.findall(r"\{(\w+)\}", template)
        
        for placeholder in placeholders:
            if placeholder in variables:
                value = variables[placeholder]
                if value is None:
                    value = ""
                result = result.replace(f"{{{placeholder}}}", str(value))
            else:
                missing.append(placeholder)
                if not strict:
                    result = result.replace(f"{{{placeholder}}}", f"[{placeholder}]")
        
        return result, missing
    
    def auto_select_template(self, prompt: str) -> Optional[str]:
        """Auto-select best template based on prompt content"""
        prompt_lower = prompt.lower()
        
        # Template detection rules
        rules = [
            ("code_review", ["review", "check", "audit"], ["code", "function", "class"]),
            ("debugging", ["debug", "fix", "error", "bug"], ["code", "error"]),
            ("code_generation", ["create", "write", "generate", "implement"], ["code", "function", "class", "script"]),
            ("architecture", ["design", "architect", "structure"], ["system", "application", "service"]),
            ("research", ["research", "find", "investigate"], ["topic", "question"]),
            ("documentation", ["document", "doc", "readme"], ["code", "project", "api"]),
        ]
        
        for template_name, action_words, context_words in rules:
            if any(w in prompt_lower for w in action_words):
                if any(w in prompt_lower for w in context_words):
                    return template_name
        
        return None


# =============================================================================
# PROCESSING RESULT
# =============================================================================

@dataclass
class ProcessingResult:
    """Result of prompt pre-processing"""
    original: str
    processed: str
    
    # Quality
    quality_score: Optional[QualityScore] = None
    
    # Enhancements
    enhancements_applied: List[str] = field(default_factory=list)
    context_changes: List[str] = field(default_factory=list)
    template_used: Optional[str] = None
    
    # Metrics
    original_tokens: int = 0
    processed_tokens: int = 0
    
    @property
    def token_change(self) -> int:
        return self.processed_tokens - self.original_tokens
    
    @property
    def was_modified(self) -> bool:
        return self.original != self.processed


# =============================================================================
# MAIN PROCESSOR
# =============================================================================

class ProcessorConfig(BaseModel):
    """Prompt processor configuration"""
    # Enhancement
    auto_enhance: bool = True
    add_structure: bool = True
    add_constraints: bool = True
    
    # Context
    prune_context: bool = True
    max_context_tokens: int = 8000
    
    # Templates
    auto_apply_templates: bool = False
    
    # Quality
    score_prompts: bool = True
    min_quality_threshold: float = 0.3
    auto_improve_if_poor: bool = True


class PromptProcessor:
    """
    Main prompt pre-submission processor.
    
    Orchestrates:
    - Quality scoring
    - Enhancement
    - Context pruning
    - Template application
    """
    
    def __init__(self, config: Optional[ProcessorConfig] = None):
        self.config = config or ProcessorConfig()
        
        self.scorer = QualityScorer()
        self.enhancer = PromptEnhancer()
        self.pruner = ContextPruner(max_context_tokens=self.config.max_context_tokens)
        self.template_engine = TemplateEngine()
    
    def process(
        self,
        prompt: str,
        context: Optional[str] = None,
        task_type: Optional[str] = None,
        template_variables: Optional[Dict[str, Any]] = None,
    ) -> ProcessingResult:
        """
        Process prompt before submission.
        """
        result = ProcessingResult(
            original=prompt,
            processed=prompt,
            original_tokens=len(prompt) // 4,
        )
        
        all_enhancements = []
        
        # 1. Score quality
        if self.config.score_prompts:
            result.quality_score = self.scorer.score(prompt, context)
            
            # Auto-improve if poor
            if (self.config.auto_improve_if_poor and 
                result.quality_score.level == PromptQuality.POOR):
                # Force enhancements
                enhanced, enhancements = self.enhancer.enhance(
                    result.processed,
                    task_type=task_type,
                    add_structure=True,
                    add_constraints=True,
                )
                result.processed = enhanced
                all_enhancements.extend(enhancements)
        
        # 2. Apply template if requested
        if template_variables:
            template_name = task_type or self.template_engine.auto_select_template(prompt)
            if template_name:
                rendered, missing = self.template_engine.apply(
                    template_name,
                    {**template_variables, "prompt": result.processed},
                )
                if rendered and not missing:
                    result.processed = rendered
                    result.template_used = template_name
                    all_enhancements.append(f"template:{template_name}")
        
        # 3. Auto-apply template
        elif self.config.auto_apply_templates:
            template_name = self.template_engine.auto_select_template(prompt)
            if template_name:
                result.template_used = template_name
                all_enhancements.append(f"auto_template:{template_name}")
        
        # 4. Enhance prompt
        if self.config.auto_enhance:
            enhanced, enhancements = self.enhancer.enhance(
                result.processed,
                task_type=task_type,
                add_structure=self.config.add_structure,
                add_constraints=self.config.add_constraints,
            )
            result.processed = enhanced
            all_enhancements.extend(enhancements)
        
        # 5. Prune context
        if context and self.config.prune_context:
            pruned_context, context_changes = self.pruner.prune(context)
            result.context_changes = context_changes
            
            # Append pruned context
            if pruned_context and pruned_context != context:
                result.processed = f"{result.processed}\n\n## Context\n{pruned_context}"
                all_enhancements.append("context_appended")
        
        result.enhancements_applied = list(set(all_enhancements))
        result.processed_tokens = len(result.processed) // 4
        
        # Re-score if modified
        if result.was_modified and self.config.score_prompts:
            result.quality_score = self.scorer.score(result.processed, context)
        
        return result
    
    def quick_check(self, prompt: str) -> Tuple[bool, List[str]]:
        """
        Quick quality check without processing.
        
        Returns (is_acceptable, issues).
        """
        score = self.scorer.score(prompt)
        
        is_acceptable = score.overall >= self.config.min_quality_threshold
        
        return is_acceptable, score.issues
    
    def suggest_improvements(self, prompt: str) -> List[str]:
        """Get improvement suggestions for prompt"""
        score = self.scorer.score(prompt)
        return score.suggestions


# Global processor instance
_processor: Optional[PromptProcessor] = None


def get_processor(config: Optional[ProcessorConfig] = None) -> PromptProcessor:
    """Get global processor instance"""
    global _processor
    if _processor is None:
        _processor = PromptProcessor(config)
    return _processor
