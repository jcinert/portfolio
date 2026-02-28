"""
This script generates a "golden set" of evaluation data for the retriever.

It works by:
1. Loading the processed news dataset from the specified Parquet file.
2. Randomly sampling N articles from the dataset.
3. For each sampled article, it uses an Azure OpenAI model to generate a
   plausible user search query based on the article's 'brief'.
4. It outputs the results to a JSON Lines (.jsonl) file in the evaluation folder,
   where each line is a JSON object containing the generated query and the expected unique ID.
"""

import argparse
import pandas as pd
from pathlib import Path
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import AzureChatOpenAI

from config.settings import Settings


# Define the output structure using Pydantic for validation and clarity
class GoldenSample(BaseModel):
    query: str = Field(description="The generated search query.")
    expected_doc_ids: List[str] = Field(
        description="The list of unique document IDs expected to be relevant."
    )


def generate_evaluation_set(
    settings: Settings,
    num_samples: int,
    output_file: str,
) -> None:
    """
    Loads the processed dataset, generates queries using an LLM, and saves the golden set.
    """
    print("--- Starting Golden Set Generation ---")

    # 1. Load the processed dataset from the path specified in your config
    processed_data_file_path = settings.get_processed_data_file_path()
    print(f"Loading processed data from: {processed_data_file_path}")
    try:
        df = pd.read_parquet(processed_data_file_path)
    except FileNotFoundError:
        print(f"Error: Processed data file not found at {processed_data_file_path}")
        print("Please run the preprocessing step first to generate processed data.")
        return

    # Ensure unique_id is present and is of string type
    if "unique_id" not in df.columns:
        print("Error: 'unique_id' column not found in processed data.")
        print("Please regenerate the processed data with unique IDs.")
        return
    else:
        df["unique_id"] = df["unique_id"].astype(str)

    # 2. Get random samples
    if len(df) < num_samples:
        print(
            f"Warning: Requested {num_samples} samples, but dataset only has {len(df)} rows. Using all rows."
        )
        samples_df = df
    else:
        samples_df = df.sample(
            n=num_samples, random_state=settings.evaluation_random_seed
        )

    print(f"Selected {len(samples_df)} random samples to process.")

    # 3. Initialize the Azure OpenAI model
    print(f"Initializing Azure LLM: {settings.azure_llm_deployment}")
    llm = AzureChatOpenAI(
        azure_deployment=settings.azure_llm_deployment,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        api_version=settings.azure_openai_api_version,
    )

    # 4. Define the prompt for the LLM
    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert at creating concise search engine queries. "
                "Based on the provided news summary, generate a short search query (3-7 words) "
                "that a user would type to find this exact article. "
                "Output ONLY the search query and nothing else.",
            ),
            ("human", "News Summary:\n---\n{brief}\n---\nSearch Query:"),
        ]
    )

    chain = prompt_template | llm

    # 5. Ensure output directory exists
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 6. Generate queries and write to file
    generated_count = 0
    with open(output_file, "w", encoding="utf-8") as f:
        for _, row in samples_df.iterrows():
            brief = row.get("brief")
            unique_id = row["unique_id"]

            if not brief or not isinstance(brief, str):
                print(
                    f"Skipping unique_id {unique_id} due to missing or invalid 'brief'."
                )
                continue

            try:
                # Invoke the LLM chain
                response = chain.invoke({"brief": brief})
                generated_query = response.content.strip().strip(
                    '"'
                )  # Clean up LLM output

                if not generated_query:
                    print(
                        f"Warning: LLM returned an empty query for unique_id {unique_id}. Skipping."
                    )
                    continue

                # Limit query length if specified
                if len(generated_query) > settings.evaluation_max_query_length:
                    generated_query = generated_query[
                        : settings.evaluation_max_query_length
                    ].strip()

                # Create the golden sample record
                sample = GoldenSample(
                    query=generated_query, expected_doc_ids=[unique_id]
                )

                # Write the JSON object to a new line in the file
                f.write(sample.model_dump_json() + "\n")
                generated_count += 1

                if settings.debug:
                    print(f"  - ID: {unique_id} -> Query: '{generated_query}'")

            except Exception as e:
                print(f"An error occurred while processing unique_id {unique_id}: {e}")

    print("\n--- Generation Complete ---")
    print(
        f"Successfully generated and saved {generated_count} samples to '{output_file}'."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a golden sample evaluation set using an LLM."
    )
    parser.add_argument(
        "-n",
        "--num-samples",
        type=int,
        help="Number of random samples to generate (default from config).",
    )
    parser.add_argument(
        "-o",
        "--output-file",
        type=str,
        help="Path to the output JSONL file (default: evaluation folder).",
    )
    args = parser.parse_args()

    # Load settings from your configuration files
    try:
        project_settings = Settings()

        # Use config defaults if not specified
        num_samples = (
            args.num_samples or project_settings.evaluation_default_num_samples
        )
        output_file = args.output_file or project_settings.get_evaluation_file_path(
            project_settings.golden_set_file
        )

        generate_evaluation_set(
            settings=project_settings,
            num_samples=num_samples,
            output_file=output_file,
        )
    except FileNotFoundError as e:
        print(f"Error: Could not load configuration. {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
