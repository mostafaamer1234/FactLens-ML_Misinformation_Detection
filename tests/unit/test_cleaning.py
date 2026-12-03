import pandas as pd

from factlens.cleaning import build_document, clean_text, clean_title
from factlens.pipeline import legacy_documents


def test_agency_dateline_removed_and_headline_kept():
    doc = build_document("As budget fight looms, Republicans flip script",
                         "WASHINGTON (Reuters) - The head of a faction said on Tuesday.")
    assert doc.startswith("As budget fight looms")
    assert "reuters" not in doc.lower() and "WASHINGTON" not in doc


def test_legacy_cleaner_deleted_real_headlines_regression():
    """The bug v2 fixes: cleaning title + body together removed the REAL headline."""
    df = pd.DataFrame({"title": ["Senate passes tax bill"], "text": ["WASHINGTON (Reuters) - The Senate voted."]})
    assert "senate passes" not in legacy_documents(df)[0].lower()
    assert "senate passes" in build_document(df["title"][0], df["text"][0]).lower()


def test_caps_dateline_without_agency_removed_but_normal_sentence_kept():
    assert clean_text("NEW YORK - Stocks rose on Friday.") == "Stocks rose on Friday"
    assert clean_text("In a statement - officials said more.").startswith("In a statement")


def test_outlet_markup_removed():
    out = clean_text("Big news @someuser https://t.co/abc pic.twitter.com/xyz (VIDEO) via YouTube. "
                     "Featured image via Getty Images. Photo by Joe Raedle/Getty Images.")
    for cue in ("@", "http", "pic.twitter", "video", "via", "featured", "getty", "photo by"):
        assert cue not in out.lower(), cue
    assert out.startswith("Big news")


def test_bare_links_without_scheme_removed():
    out = clean_text("Read the statement at bit.ly/2kXyZ and breitbart.com/big-government/2017/x today. U.S. agrees.")
    assert "bit" not in out and "breitbart" not in out
    assert out.endswith("U.S. agrees")


def test_title_tags_removed():
    assert clean_title(" WATCH: Trump Goes Nuts (VIDEO)") == "Trump Goes Nuts"
    assert clean_title("Factbox: Trump on Twitter") == "Trump on Twitter"


def test_typography_is_normalised_so_both_classes_tokenise_alike():
    real_style = "He said it ’won’t’ happen. Officials agreed."
    fake_style = "He said it won t happen.Officials agreed."
    assert clean_text(real_style) == clean_text(fake_style)


def test_tweet_embed_signature_removed_but_tweet_text_kept():
    out = clean_text("Big win today! - Donald J. Trump (@realDonaldTrump) June 5, 2017")
    assert out == "Big win today!"


def test_reuters_trump_tweet_boilerplate_removed():
    out = clean_text("The following statements were posted to the verified Twitter accounts of U.S. "
                     "President Donald Trump, @realDonaldTrump and @POTUS. The opinions expressed are his own. "
                     "Reuters has not edited the statements or confirmed their accuracy. Tax cuts now!")
    assert out == "Tax cuts now!"


def test_cleaning_is_idempotent():
    samples = ["WASHINGTON (Reuters) - A. B said.Then more", "Plain text, nothing to remove.", "",
               "LONDON - x @y https://z (IMAGES) end"]
    for s in samples:
        once = clean_text(s)
        assert clean_text(once) == once


def test_none_and_non_string_inputs():
    assert clean_text(None) == "" and build_document(None, None) == ""
    assert clean_text(123) == "123"


def test_glued_year_and_handle_signature_without_dash_removed():
    out = clean_text("Read it pic.twitter.com/x Donald J. Trump (@realDonaldTrump) December 31, 2017Trump s tweet was odd.")
    assert "2017" not in out and "realdonaldtrump" not in out.lower()
    assert out.endswith("Trump s tweet was odd")
    assert clean_text("In 2016Officials met") == "In 2016 Officials met"


def test_source_link_boilerplate_removed():
    assert clean_text("Tax cuts are coming. Source link: today") == "Tax cuts are coming. today"
