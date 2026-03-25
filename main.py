import json
import os
from dotenv import load_dotenv
from firecrawl import Firecrawl
from transformers import pipeline
import re

load_dotenv()
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")

_firecrawl_instance = None

def _get_firecrawl():
    global _firecrawl_instance
    if _firecrawl_instance is None:
        _firecrawl_instance = Firecrawl(api_key=FIRECRAWL_API_KEY)
    return _firecrawl_instance

cache_file = ".cache"
cache = {}
if os.path.exists(cache_file):
    with open(cache_file, 'r') as f:
        cache = json.load(f)

NEWS_SITES = [
    "https://apnews.com",
    "https://www.reuters.com",
    "https://www.bbc.com/news",
    "https://techcrunch.com",
    "https://www.theguardian.com/international",
    "https://www.wired.com",
    "https://arstechnica.com",
]

def parse_llm_json(response_string):
    # 1. Clean the string: Remove potential Markdown formatting with regex
    cleaned_string = response_string.strip()

    # Remove markdown code fence wrappers like ```json ... ```, ``` ... ```
    cleaned_string = re.sub(r"^```(?:json)?\s*", "", cleaned_string, flags=re.IGNORECASE)
    cleaned_string = re.sub(r"\s*```$", "", cleaned_string)

    cleaned_string = cleaned_string.strip()

    # Strip escaped characters
    cleaned_string = cleaned_string.encode().decode('unicode_escape')

    print(cleaned_string)

    # Remove truncated dictionary entries at the end
    max_attempts = 100
    for _ in range(max_attempts):
        try:
            parsed_data = json.loads(cleaned_string)
            break
        except json.JSONDecodeError:
            last_brace = cleaned_string.rfind('{')
            last_bracket = cleaned_string.rfind('[')
            last_pos = max(last_brace, last_bracket)
            if last_pos != -1:
                cleaned_string = cleaned_string[:last_pos] + '}]'
            else:
                if len(cleaned_string) == 0:
                    return None
                cleaned_string = cleaned_string[:-1] + '}]'
    else:
        print("Failed to parse even after trimming")
        return None

    return parsed_data


def get_cached_content(url):
    if url in cache:
        print(f"Using cached content for {url}")
        return cache[url]
    else:
        print(f"Scraping {url}")
        scraped = _get_firecrawl().scrape(url, formats=["markdown"])
        content = (
            scraped.get("markdown", "")
            if isinstance(scraped, dict)
            else str(scraped)
        )
        cache[url] = content
        return content


def ask_llm(llm, system, user, max_tokens=500, temperature=0.2):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    result = llm(messages, max_new_tokens=max_tokens, temperature=temperature)
    return result[0]["generated_text"][-1]["content"]


def extract_stories_from_site(llm, content, site_url):
    """Ask the LLM to pull out up to 10 headlines from scraped markdown."""
    prompt = (
        f"From the following scraped content of {site_url}, list up to 10 news story "
        "headlines and a one-sentence description for each.\n"
        "Format each story as a JSON string with 'headline' and 'description' fields.\n\n"
        f"Content:\n{content[:4000]}"
    )
    response = ask_llm(
        llm,
        "You are a news analyst that extracts story headlines from website content.",
        prompt,
        max_tokens=800,
    )

    headline_pattern = r'<headline>(.*?)</headline>'
    description_pattern = r'<description>(.*?)</description>'

    stories = []
    current = {}

    parsed_response = parse_llm_json(response)
    if isinstance(parsed_response, list):
        for item in parsed_response:
            headline = item.get("headline", "").strip()
            description = item.get("description", "").strip()
            if headline:
                stories.append({"headline": headline, "description": description, "site": site_url})
        return stories

    print("Response not valid JSON")
    return


def group_stories(llm, all_stories):
    """Ask the LLM to cluster the full story list by shared news event."""

    headlines_text = str({i: {'site': s['site'], 'headline': s['headline']} for i, s in enumerate(all_stories)})
    prompt = (
        "Below is a JSON object of news story headlines from various sites keyed by index. "
        "Group the ones that are about the same news event together. There can be multiple groups. The groups must be contained in an array.\n"
        "Format the groups as a JSON string, with each group having a 'topic' and 'headlines' field. The 'headlines' field should be a list of strings containing the headlines of relevant stories in the original list.\n\n"
        f"Headlines:\n\njson```{headlines_text}```"
    )
    response = ask_llm(
        llm,
        "You are a news analyst that groups related news stories together.",
        prompt,
        max_tokens=1200,
        temperature=0.7
    )

    groups = []

    parsed_response = parse_llm_json(response)
    if isinstance(parsed_response, (list, dict)):
        parsed_response = [parsed_response] if isinstance(parsed_response, dict) else parsed_response
        for item in parsed_response:
            topic = item.get("topic", "").strip()
            headlines = item.get("headlines", [])
            if topic and isinstance(headlines, list):
                matched_headlines = [all_stories[i]["headline"] for i in range(len(all_stories)) if all_stories[i]["headline"] in headlines]
                matched_stories = [s for s in all_stories if s["headline"] in matched_headlines]
                groups.append({
                    "topic": topic,
                    "indices": [all_stories.index(s) for s in all_stories if s["headline"] in headlines],
                    "matched_headlines": matched_headlines,
                    "stories": matched_stories,
                })
        return groups
    print("Response not valid JSON")
    return []


def summarize_group(llm, stories):
    """Generate an overall summary plus a per-site take for each story in the group."""
    stories_text = "\n".join(
        f"[{s['site']}]: {s['headline']} — {s.get('description', '')}"
        for s in stories
    )

    overall = ask_llm(
        llm,
        "You are a neutral news summarizer.",
        f"Write a 2-3 sentence summary of this news story based on the following reports:\n\n{stories_text}",
        max_tokens=250,
    )

    per_site = {}
    for story in stories:
        per_site[story["site"]] = ask_llm(
            llm,
            "You are a news analyst.",
            (
                f"In 1-2 sentences, describe how {story['site']} frames this story:\n\n"
                f"Headline: {story['headline']}\n"
                f"Description: {story.get('description', '')}"
            ),
            max_tokens=120,
        )

    return overall, per_site

def analyze_story(llm, article_text):
    system = (
        "You are an Intelligence Analyst specializing in Objective Source Verification. "
        "Your task is to extract raw facts, identify loaded language, and separate "
        "verifiable events from author opinions. Output your analysis STRICTLY as a Markdown table. "
        "Do not include conversational filler."
    )
    user = f"Analyze the following text. Extract the facts, note the loaded language, and identify the bias.\n\n<article>\n{article_text}\n</article>"

    print("Generating analysis...")
    return ask_llm(llm, system, user, max_tokens=800)



def run_pipeline(progress_cb=None):
    """Run the full news aggregation pipeline.

    progress_cb, if provided, is called with a dict event at each stage.
    Returns (results, analysis) where results is a list of story dicts.
    """

    def emit(event):
        if progress_cb:
            progress_cb(event)

    emit({"type": "stage", "stage": "model_loading", "message": "Initializing model..."})
    llm = pipeline("text-generation", model="google/gemma-3-1b-it")
    emit({"type": "stage", "stage": "model_ready", "message": "Model loaded."})

    # Step 1: Scrape each site and extract individual stories
    all_stories = []
    for url in NEWS_SITES:
        emit({"type": "scraping", "url": url, "message": f"Scraping {url}"})
        try:
            content = get_cached_content(url)
            stories = extract_stories_from_site(llm, content, url)
            if stories:
                all_stories.extend(stories)
                emit({"type": "stories_extracted", "url": url, "stories": stories, "count": len(stories)})
            else:
                emit({"type": "error_partial", "url": url, "message": "No stories extracted"})
        except Exception as e:
            emit({"type": "error_partial", "url": url, "message": str(e)})

    emit({"type": "stage", "stage": "grouping", "message": f"Grouping {len(all_stories)} stories across sites..."})

    # Step 2: Cluster stories by shared event
    groups = group_stories(llm, all_stories)

    # Step 3: Rank groups by cross-site coverage
    for group in groups:
        group["site_count"] = len(set(s["site"] for s in group.get("stories", [])))
    groups.sort(key=lambda g: g["site_count"], reverse=True)
    top_10 = [g for g in groups if g.get("stories")][:10]

    emit({"type": "stage", "stage": "summarizing", "message": f"Summarizing top {len(top_10)} stories..."})

    # Step 4: Summarize top 10
    results = []
    for rank, group in enumerate(top_10, 1):
        emit({"type": "summarizing", "rank": rank, "topic": group["topic"]})
        overall_summary, site_summaries = summarize_group(llm, group["stories"])
        result = {
            "rank": rank,
            "topic": group["topic"],
            "site_count": group["site_count"],
            "sites": list(set(s["site"] for s in group["stories"])),
            "overall_summary": overall_summary,
            "site_summaries": site_summaries,
            "stories": group["stories"],
        }
        results.append(result)
        emit({"type": "story_ready", "result": result})

    # Step 5: Bias analysis on a sample article
    emit({"type": "stage", "stage": "analyzing", "message": "Running critical analysis..."})
    article_url = "https://www.bbc.com/news/live/cn8dldl0jx9t"
    article_text = get_cached_content(article_url)
    analysis = analyze_story(llm, article_text)
    emit({"type": "analysis_ready", "analysis": analysis, "url": article_url})

    # Save cache
    with open(cache_file, "w") as f:
        json.dump(cache, f)

    emit({"type": "complete", "results": results, "analysis": analysis})
    return results, analysis


if __name__ == "__main__":
    def _print_progress(event):
        t = event.get("type")
        if t == "stage":
            print(event["message"])
        elif t == "stories_extracted":
            print(f"  Extracted {event['count']} stories from {event['url']}")
        elif t == "summarizing":
            print(f"  Summarizing #{event['rank']}: {event['topic']}")
        elif t == "story_ready":
            r = event["result"]
            print(f"\n#{r['rank']}: {r['topic']}")
            print(f"  {r['overall_summary']}")
        elif t == "analysis_ready":
            print("\n--- ANALYSIS ---\n" + event["analysis"])
        elif t == "error_partial":
            print(f"  Warning: {event['message']}")
        elif t == "error":
            print(f"ERROR: {event['message']}")

    run_pipeline(progress_cb=_print_progress)
    print("\nDone!")