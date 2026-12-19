import argparse
from types import SimpleNamespace
import asyncio
import logging
import os
from datetime import datetime, timezone

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

from bot import config as cfg
from bot.cells import CURRENT_CELL, grid
from bot import features
from bot.checks import disagreement_pass, sanity_pass
from bot.dossiers import SOURCES, build_dossiers, combine_dossiers, source_flags
from bot.fact_sheet import build_fact_sheet
from bot.log_store import write_question_log, write_run_log
from bot.postprocess import (
    aggregate_binary,
    canonicalize_options,
    _collapse_at_closed_bounds,
    geometric_mc,
    hybrid_quantile_average,
    parse_stated_probabilities,
    pin_percentiles,
    to_jsonable,
)
from bot.planner import plan_cruxes
from bot.prompt_rules import (evidence_test_options, forecast_rules, point_mass_anchors, point_mass_prompt,
                              status_quo_procedure)
from bot.sources import nest_headings
from bot.target import build_target, target_block
from bot.test_selection import select_test_question

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


async def _none():
    return None


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. Here are the criteria:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            {forecast_rules()}

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        # Raw cell value (logged as-is); bounding/clipping happens only in aggregation.
        decimal_pred = float(binary_prediction.prediction_in_decimal)

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            {forecast_rules()}

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        stated_instructions, stated_lines = self._stated_probability_prompt(question)
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            {forecast_rules()}

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 1 should always be less than the value for percentile 5, and so on.
            - Give all ten percentiles listed below, including the 1st, 5th, 95th and 99th, so the tails reflect your own judgment.
            {stated_instructions}

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 1: XX (lowest number value)
            Percentile 5: XX
            Percentile 10: XX
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX
            Percentile 95: XX
            Percentile 99: XX (highest number value)
            {stated_lines}
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            {self._percentile_parsing_message()}
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = self._pin_to_stated_probabilities(question, percentile_list, reasoning)
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        stated_instructions, stated_lines = self._stated_probability_prompt(question)
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            {forecast_rules()}

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 1 and increasing from there.
            - Give all ten percentiles listed below, including the 1st, 5th, 95th and 99th, so the tails reflect your own judgment.
            {stated_instructions}

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 1: YYYY-MM-DD (oldest date)
            Percentile 5: YYYY-MM-DD
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            Percentile 95: YYYY-MM-DD
            Percentile 99: YYYY-MM-DD (newest date)
            {stated_lines}
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            {self._percentile_parsing_message()}
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        percentile_list = self._pin_to_stated_probabilities(question, percentile_list, reasoning)
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ############################ STATED PROBABILITIES (numeric/date) ############################
    # See pin_percentiles in bot/postprocess.py for why these exist.

    @staticmethod
    def _bounds_as_floats(question: NumericQuestion | DateQuestion) -> tuple[float, float]:
        if isinstance(question, DateQuestion):
            return question.lower_bound.timestamp(), question.upper_bound.timestamp()
        return float(question.lower_bound), float(question.upper_bound)

    def _stated_probability_prompt(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        """(instructions, answer lines) asking for the cumulative probability at each open
        bound and, for date questions, at today."""
        upper_msg_value, lower_msg_value = (
            (question.upper_bound.date().isoformat(), question.lower_bound.date().isoformat())
            if isinstance(question, DateQuestion)
            else (question.upper_bound, question.lower_bound)
        )
        explain, lines = [], []
        if question.open_lower_bound:
            explain.append(f"- Probability below the lower bound: the chance the outcome is {'earlier' if isinstance(question, DateQuestion) else 'lower'} than {lower_msg_value}.")
            lines.append("Probability below the lower bound: XX%")
        lo, hi = self._bounds_as_floats(question)
        now = datetime.now(timezone.utc)
        if isinstance(question, DateQuestion) and lo < now.timestamp() < hi:
            explain.append(
                f"- Probability before today: the chance the event already happened on a date before today ({now.date().isoformat()}). Write 0% if it has not happened."
            )
            lines.append("Probability before today: XX%")
        if question.open_upper_bound:
            explain.append(f"- Probability above the upper bound: the chance the outcome is {'later' if isinstance(question, DateQuestion) else 'higher'} than {upper_msg_value}.")
            lines.append("Probability above the upper bound: XX%")
        if not lines:
            return "", ""
        instructions = (
            "After the percentiles, also state these cumulative probabilities directly. They set the forecast "
            "exactly at those points, so make them agree with your percentiles. A percentile may lie beyond an "
            "open bound; write the value you actually expect.\n" + "\n".join(explain)
        )
        return instructions, "\n".join(lines)

    def _pin_to_stated_probabilities(
        self,
        question: NumericQuestion | DateQuestion,
        percentile_list: list[Percentile],
        reasoning: str,
    ) -> list[Percentile]:
        stated = parse_stated_probabilities(reasoning)
        lo, hi = self._bounds_as_floats(question)
        anchors = []
        if question.open_lower_bound and "below" in stated:
            anchors.append((stated["below"], lo))
        if question.open_upper_bound and "above" in stated:
            anchors.append((1 - stated["above"], hi))
        now = datetime.now(timezone.utc).timestamp()
        if isinstance(question, DateQuestion) and "past" in stated and lo < now < hi:
            anchors.append((stated["past"], now))
        if not anchors:
            return percentile_list
        kept, beyond, contradicting = pin_percentiles(
            [(x.percentile, x.value) for x in percentile_list], anchors,
            lower=lo, upper=hi,
            open_lower=question.open_lower_bound, open_upper=question.open_upper_bound,
        )
        if beyond:  # expected: the stated probability already covers the mass past the bound
            logger.info(f"{question.page_url}: replaced {len(beyond)} percentile(s) past an open bound with the stated probability")
        if contradicting:
            logger.warning(
                f"{question.page_url}: dropped {len(contradicting)} percentile(s) that contradict "
                f"the stated probabilities {stated}: {contradicting}"
            )
        return [Percentile(percentile=p, value=v) for p, v in kept]

    @staticmethod
    def _percentile_parsing_message() -> str:
        return (
            "- 'Percentile N' means the N-th percentile: return it as N/100 (Percentile 1 -> 0.01, Percentile 99 -> 0.99).\n"
            "- Ignore lines that start with 'Probability below', 'Probability above' or 'Probability before'. They are not percentiles."
        )

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )



class ThreeByThreeBot(FallTemplateBot2026):
    """Three research dossiers, three forecasting models.

    1x3 (ONE_BY_THREE on, the default): each model reads every dossier that succeeded and makes
    one forecast, so there are 3 per question. 3x3 (off): each model forecasts from each dossier
    separately, so there are 9, and a failed dossier drops its row. Aggregation: binary = mean of
    log-odds, then clipped; MC = mean (framework); numeric/date = pooled tails + averaged quantiles."""

    _max_concurrent_questions = 3
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.forecasters = cfg.build_forecasters()
        self.planners = None  # set to cfg.build_forecasters(cfg.PLANNER_EFFORT) when run; tests use the forecasters
        self.dossiers: dict[int, dict[str, str]] = {}  # what the forecasters read
        self.dossier_details: dict[int, dict] = {}  # Dossier objects: raw text, sources, prose length
        self.targets: dict[int, dict | None] = {}
        self.compare_switch: str | None = None  # compare mode: the feature switch being tested
        self._compare_lock = asyncio.Lock()
        self.compare_repeats = 2  # forecasts per model and setting, to see past one model's own noise
        self.plans: dict[int, dict | None] = {}  # planner cruxes per question (bot/planner.py)
        self.fact_sheets: dict[int, dict | None] = {}  # computed fact sheet (bot/fact_sheet.py)
        self.checks: dict[int, list[dict]] = {}  # sanity and disagreement check results (bot/checks.py)
        self.review: set[int] = set()  # questions a check marked for a human look
        self.mc_raw_sums: dict[tuple[int, str], float] = {}  # MC probabilities' sum before cleanup
        self.dossier_errors: dict[int, dict[str, str]] = {}
        self.dossier_flags: dict[int, dict[str, dict]] = {}
        self.members: dict[int, list[dict]] = {}
        self.log_mode: str | None = None  # set to the run mode to log each question as it finishes
        self.logged_urls: set[str] = set()

    @property
    def expected_total_predictions(self) -> int:
        # The library's minimum-success rule (required_successful_predictions x this) must count
        # forecasts per question as they really are: 3 in the 1x3, 9 in the 3x3.
        return self.research_reports_per_question * (len(cfg.MODELS) if features.on("ONE_BY_THREE")
                                                     else self.predictions_per_research_report)

    # ---- log each question as soon as it is posted (or fails), not at the end of the run ----
    async def _run_individual_question(self, question):
        try:
            report = await super()._run_individual_question(question)
        except Exception as e:
            if self.log_mode is not None:
                write_question_log(self, question, self.log_mode, error=e)
            raise
        if self.log_mode is not None:
            write_question_log(self, question, self.log_mode, report=report)
        return report

    # ---- research: target, plan, fact sheet and dossiers, once per question ----
    async def run_research(self, question: MetaculusQuestion) -> str:
        pid = question.id_of_post
        async with self._concurrency_limiter:
            # The target comes first: the planners need to know what is being measured.
            target = await build_target(question, self.get_llm("parser", "llm")) if features.on("TARGET_SPEC") else None
            self.targets[pid] = target
            target_text = (target or {}).get("text", "")
            planning = (plan_cruxes(question, self.planners or self.forecasters, target_text)
                        if cfg.use_planner() else _none())
            sheet_task = build_fact_sheet(question) if features.on("FACT_SHEET") else _none()
            plan, sheet = await asyncio.gather(planning, sheet_task)
            details, errors = await build_dossiers(question, (plan or {}).get("cruxes"), target_text)
        self.plans[pid] = plan
        self.fact_sheets[pid] = sheet
        dossiers = {k: d.for_forecasters() for k, d in details.items()}  # [n] markers, no URLs
        self.dossiers[pid] = dossiers
        self.dossier_details[pid] = details
        self.dossier_errors[pid] = errors
        self.dossier_flags[pid] = {k: source_flags(d.raw) for k, d in details.items()}  # raw keeps the URLs
        self.members.setdefault(pid, [])
        self.checks.setdefault(pid, [])
        if not dossiers:
            raise RuntimeError(f"All three research dossiers failed: {errors}")
        notepad = await self._get_notepad(question)
        notepad.note_entries["dossiers"] = dossiers
        notepad.note_entries["grid"] = grid(list(dossiers), seed=f"{pid}:{os.getenv('GITHUB_RUN_ID', 'local')}")
        research = combine_dossiers({k: d.for_comment() for k, d in details.items()}, errors)  # full URLs
        if sheet and sheet.get("text"):
            research = "## Fact sheet (computed in code)\n" + nest_headings(sheet["text"], 3) + "\n\n" + research
        return research

    def _cell_input(self, question, cell, notes: list[str]) -> str:
        """What one forecaster reads: the fact sheet, then its dossier (3x3) or all dossiers in its
        order (1x3), then any reviewer notes or follow-up research."""
        pid = question.id_of_post
        dossiers = self.dossiers[pid]
        sheet = (self.fact_sheets.get(pid) or {}).get("text")
        target = (self.targets.get(pid) or {}).get("text")
        parts = [target_block(target)] if target else []
        if sheet:
            parts.append("## Fact sheet (computed in code from the resolution source; check it against the raw rows shown)\n"
                         + nest_headings(sheet, 3))
        if cell.order:
            parts.append("Read all available dossiers. Check consequential claims and labels "
                         "against the criteria. Where sources disagree, say which you trust and why.")
            parts += [f"## Dossier {d}: {SOURCES[d][0]}\n{nest_headings(dossiers[d], 3)}" for d in cell.order]
        else:
            parts.append(dossiers[cell.dossier])
        parts += notes
        return "\n\n".join(parts)

    # ---- run one forecast per cell, then the checks ----
    async def _research_and_make_predictions(self, question):
        notepad = await self._get_notepad(question)
        notepad.total_research_reports_attempted += 1
        research = await self.run_research(question)
        summary_report = await self.summarize_research(question, research)
        cells = notepad.note_entries["grid"]
        if self.compare_switch:
            async with self._compare_lock:  # the switch is an environment variable: one question at a time
                return await self._compare(question, cells, research, summary_report)
        runs = await asyncio.gather(*[self._forecast_cell(question, c) for c in cells], return_exceptions=True)
        if features.on("SANITY_CHECKS"):
            runs = await sanity_pass(self, question, cells, runs)
        if features.on("DISAGREEMENT_CHECK") and features.on("ONE_BY_THREE"):
            runs = await disagreement_pass(self, question, cells, runs)
        valid = [r[1] for r in runs if not isinstance(r, BaseException) and r is not None]
        errors = [f"{type(r).__name__}: {r}" for r in runs if isinstance(r, BaseException)]
        if errors:
            logger.warning(f"Encountered errors while predicting: {errors}")
        if not valid:
            excs = [r for r in runs if isinstance(r, BaseException)] or [RuntimeError("every forecast was dropped")]
            raise ExceptionGroup(f"Error while running research and predictions: {errors}", excs)
        return ResearchWithPredictions(
            research_report=research, summary_report=summary_report,
            errors=errors, predictions=valid,
        )

    async def _compare(self, question, cells, research, summary_report):
        """Compare mode: the same research and reading order, forecast with one switch off, then on.
        No checks or redos, so the switch is the only difference. The log tags every forecast with its
        setting ("arm"); the report itself carries the "off" forecasts and is never posted."""
        name, before, kept, errors = self.compare_switch, os.environ.get(self.compare_switch), [], []
        members = self.members[question.id_of_post]
        try:
            for arm in ("off", "on"):
                os.environ[name] = "true" if arm == "on" else "false"
                start = len(members)
                runs = await asyncio.gather(*[self._forecast_cell(question, c) for _ in range(self.compare_repeats)
                                              for c in cells], return_exceptions=True)
                for record in members[start:]:
                    record["arm"] = arm
                errors += [f"{name} {arm}: {type(r).__name__}: {r}" for r in runs if isinstance(r, BaseException)]
                if arm == "off":
                    kept = [r[1] for r in runs if not isinstance(r, BaseException)]
        finally:
            os.environ.pop(name, None)
            if before is not None:
                os.environ[name] = before
        if not kept:
            raise RuntimeError(f"Every forecast with {name} off failed: {errors}")
        return ResearchWithPredictions(research_report=research, summary_report=summary_report,
                                       errors=errors, predictions=kept)

    async def _forecast_cell(self, question, cell, notes: list[str] | None = None, record: dict | None = None):
        """One forecast. Returns (record, prediction). With `record`, this is a redo: the previous
        attempt moves into record["history"] and the record is updated in place."""
        notes = notes or []
        if record is None:
            record = {"cell": cell.label, "dossier": cell.dossier, "model": cell.model, "ok": False}
            if cell.order:
                record["dossier_order"] = list(cell.order)
            self.members[question.id_of_post].append(record)
        else:
            prev = {k: record.get(k) for k in ("ok", "value", "reasoning", "error", "flag") if k in record}
            record.setdefault("history", []).append(prev)
            for k in ("value", "reasoning", "error", "flag"):
                record.pop(k, None)
            record["ok"] = False
            record["notes"] = notes
        token = CURRENT_CELL.set(cell)
        try:
            pred = await super()._make_prediction(question, self._cell_input(question, cell, notes))
            record.update(ok=True, value=to_jsonable(pred.prediction_value), reasoning=pred.reasoning)
            # The comment gets nested headings; the log above keeps the raw text.
            return record, pred.model_copy(update={"reasoning": f"[cell {cell.label}]\n{nest_headings(pred.reasoning, 3)}"})
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"[:500]
            raise
        finally:
            CURRENT_CELL.reset(token)

    async def _make_prediction(self, question, research):
        # Only nested calls (conditional sub-questions) arrive here; they keep the current cell.
        return await super()._make_prediction(question, research)

    def _create_resolved_question_parsing_message(self) -> str:
        # The template refused to parse forecasts whose reasoning says the outcome looks decided.
        # That discards exactly the cases where evidence is strongest, so parse them normally.
        return "- If the text gives a final forecast, return it, even if the text says the outcome already looks decided.\n"

    def get_llm(self, purpose="default", guarantee_type=None):
        cell = CURRENT_CELL.get()
        if purpose == "default" and cell is not None:
            return self.forecasters[cell.model]
        return super().get_llm(purpose, guarantee_type)

    # ---- prompt switches (bot/features.py) ----
    async def _binary_prompt_to_forecast(self, question, prompt):
        if features.on("STATUS_QUO_PROCEDURE"):
            prompt = status_quo_procedure(prompt)
        return await super()._binary_prompt_to_forecast(question, prompt)

    def _stated_probability_prompt(self, question):
        instructions, lines = super()._stated_probability_prompt(question)
        if not features.on("POINT_MASS_QUESTION") or isinstance(question, DateQuestion):
            return instructions, lines
        extra_explain, extra_lines = point_mass_prompt(question)
        if not extra_lines:
            return instructions, lines
        if not instructions:
            instructions = ("After the percentiles, also state these probabilities directly. They set the forecast "
                            "exactly at those points, so make them agree with your percentiles.")
        return instructions + "\n" + extra_explain, (lines + "\n" + extra_lines).strip()

    def _pin_to_stated_probabilities(self, question, percentile_list, reasoning):
        kept = self._collapse_bound_points(question, super()._pin_to_stated_probabilities(question, percentile_list, reasoning))
        if not features.on("POINT_MASS_QUESTION") or isinstance(question, DateQuestion):
            return kept
        anchors = point_mass_anchors(question, parse_stated_probabilities(reasoning))
        if not anchors:
            return kept
        lo, hi = self._bounds_as_floats(question)
        merged, _, contradicting = pin_percentiles(
            [(x.percentile, x.value) for x in kept], anchors, lower=lo, upper=hi,
            open_lower=question.open_lower_bound, open_upper=question.open_upper_bound)
        if contradicting:
            logger.warning(f"{question.page_url}: dropped {len(contradicting)} percentile(s) that contradict a stated point mass")
        return self._collapse_bound_points(question, [Percentile(percentile=p, value=v) for p, v in merged])

    def _collapse_bound_points(self, question, percentiles):
        """Several percentiles within 1% of a closed bound: keep the one carrying the mass (see
        _collapse_at_closed_bounds). Acts only when that happens; Tier 1."""
        lo, hi = self._bounds_as_floats(question)
        ref = SimpleNamespace(lower_bound=lo, upper_bound=hi, open_lower_bound=question.open_lower_bound,
                              open_upper_bound=question.open_upper_bound)
        pts = _collapse_at_closed_bounds([(x.percentile, x.value) for x in percentiles], ref)
        return [Percentile(percentile=p, value=v) for p, v in pts]

    # ---- output cleanup ----
    async def _multiple_choice_prompt_to_forecast(self, question, prompt):
        if features.on("STATUS_QUO_PROCEDURE"):
            prompt = status_quo_procedure(prompt)
        if features.on("EVIDENCE_TEST"):
            prompt = evidence_test_options(prompt)
        pred = await super()._multiple_choice_prompt_to_forecast(question, prompt)
        cell = CURRENT_CELL.get()
        if cell is not None:
            self.mc_raw_sums[(question.id_of_post, cell.label)] = sum(o.probability for o in pred.prediction_value.predicted_options)
        fixed = canonicalize_options(pred.prediction_value, question.options, cfg.MC_FLOOR)
        return pred.model_copy(update={"prediction_value": fixed})

    async def _aggregate_predictions(self, predictions, question):
        if isinstance(question, BinaryQuestion):
            # Cells arrive raw (logged raw). Mean of log-odds, then the final clip.
            ok_models = {m["model"] for m in self.members.get(question.id_of_post, []) if m["ok"]}
            return aggregate_binary([float(p) for p in predictions], len(ok_models))
        if isinstance(question, (NumericQuestion, DateQuestion)):
            try:
                return hybrid_quantile_average(predictions, question, cfg.LOGODDS_CELL_BOUNDS)
            except Exception as e:  # never lose a forecast to the aggregator: fall back to the median CDF
                logger.warning(f"{question.page_url}: hybrid aggregation failed ({e}); using median CDF")
        if isinstance(question, MultipleChoiceQuestion) and features.on("MC_GEOMETRIC"):
            return geometric_mc(predictions, question.options, cfg.MC_FLOOR)
        return await super()._aggregate_predictions(predictions, question)


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),  # CI sets WARNING so public run logs don't show reasoning
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "minibench", "test_questions", "dry_run", "metaculus_cup", "rerun", "compare"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    parser.add_argument(
        "--question-id", type=int,
        help="Testing-area post ID for a single-question smoke test (optional)",
    )
    parser.add_argument(
        "--question-ids", type=str, default="",
        help="rerun and compare modes: comma-separated post IDs to forecast, never posted",
    )
    parser.add_argument(
        "--switch", type=str, default="EVIDENCE_TEST",
        help="compare mode: the switch in bot/features.py to forecast with, off and then on",
    )
    args = parser.parse_args()
    run_mode: str = args.mode
    if run_mode in ("rerun", "compare") and not args.question_ids.strip():
        parser.error(f"{run_mode} needs --question-ids")
    if run_mode == "compare" and args.switch not in features.DEFAULTS:
        parser.error(f"unknown switch {args.switch}")
    if args.question_id is not None and run_mode not in ("test_questions", "dry_run"):
        parser.error("--question-id is only supported for testing-area modes")

    if run_mode in ("test_questions", "dry_run"):  # test runs: AskNews only if switched on
        os.environ.setdefault("USE_ASKNEWS", str(cfg.ASKNEWS_IN_TESTS).lower())
    if run_mode in ("rerun", "compare"):  # a comparison run: all three dossiers, as in the tournament
        os.environ["USE_ASKNEWS"] = "true"
    check_environment(strict=True)
    publish_to_metaculus = run_mode not in ("dry_run", "rerun", "compare")
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Models, effort levels and limits are set in bot/config.py; optional stages in bot/features.py.
    support_llm = cfg.build_support_llm()
    template_bot = ThreeByThreeBot(
        research_reports_per_question=1,
        predictions_per_research_report=9,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        required_successful_predictions=0.33,  # at least 1 of 3 forecasts (or 3 of 9 in the 3x3) must succeed
        llms={
            "default": cfg.build_forecasters()["sol"],  # only used outside the 3x3 cells
            "summarizer": support_llm,
            "researcher": "three-dossiers",  # unused label: research is custom
            "parser": support_llm,
        },
    )
    template_bot.log_mode = run_mode  # write each question's log as soon as it finishes
    template_bot.planners = cfg.build_forecasters(cfg.PLANNER_EFFORT)
    if run_mode == "rerun":  # e.g. "rerun@rerun-old": tells the two bots' logs apart
        template_bot.log_mode = f"rerun@{os.getenv('GITHUB_REF_NAME', 'local')}"
    if run_mode == "compare":
        template_bot.compare_switch = args.switch

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "minibench": "https://www.metaculus.com/tournament/minibench/",
        "dry_run": "https://www.metaculus.com/tournament/bot-testing-area/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        # Main Fall tournament ONLY. MiniBench has its own mode and workflow.
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
    elif run_mode == "minibench":
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
    elif run_mode == "dry_run":
        # One testing-area question; no post, but this STILL uses paid models.
        template_bot.skip_previously_forecasted_questions = False
        questions = client.get_all_open_questions_from_tournament("bot-testing-area")
        questions.sort(key=lambda q: (not isinstance(q, BinaryQuestion), q.id_of_post))
        selected = select_test_question(questions, args.question_id)
        print(f"PAID SMOKE TEST: exactly 1 question: {selected[0].page_url}", flush=True)
        forecast_reports = asyncio.run(
            template_bot.forecast_questions(selected, return_exceptions=True)
        )
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode in ("rerun", "compare"):
        # Old vs new bot on questions already forecast. Posting is off (publish_to_metaculus above).
        # Resolved questions are skipped: research would find the answer.
        template_bot.skip_previously_forecasted_questions = False
        ids = [int(x) for x in args.question_ids.replace(" ", "").split(",") if x]
        cap = 3 if run_mode == "compare" else 12  # compare makes four times as many forecasts per question
        if len(ids) > cap:
            raise SystemExit(f"{run_mode} is capped at {cap} questions per run (got {len(ids)})")
        selected = []
        for pid in ids:
            q = client.get_question_by_post_id(pid)
            if getattr(q, "resolution_string", None) is not None:
                print(f"SKIPPED {pid}: already resolved ({q.resolution_string})", flush=True)
                continue
            selected.append(q)
        print(f"{run_mode.upper()}, NOT POSTED: {len(selected)} questions: {[q.id_of_post for q in selected]}", flush=True)
        forecast_reports = asyncio.run(
            template_bot.forecast_questions(selected, return_exceptions=True)
        )
    elif run_mode == "test_questions":
        # Never forecast the entire testing area as an unbounded paid batch.
        template_bot.skip_previously_forecasted_questions = False
        questions = client.get_all_open_questions_from_tournament("bot-testing-area")
        questions.sort(key=lambda q: (not isinstance(q, BinaryQuestion), q.id_of_post))
        selected = select_test_question(questions, args.question_id)
        print(f"PAID SMOKE TEST: exactly 1 question: {selected[0].page_url}", flush=True)
        forecast_reports = asyncio.run(
            template_bot.forecast_questions(selected, return_exceptions=True)
        )

    write_run_log(template_bot, forecast_reports, run_mode)  # before the summary, which raises on errors
    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
