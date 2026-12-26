//! Host demo: snapshot + markdown for a corpus page.
//! cargo run --release -p noema-agent-cell --example demo -- corpus/form.html https://teahouse.example/book
use std::env;
use std::fs;

fn main() {
    let args: Vec<String> = env::args().collect();
    let path = args.get(1).map(|s| s.as_str()).unwrap_or("corpus/article.html");
    let url = args.get(2).map(|s| s.as_str()).unwrap_or("https://example.org/");
    let html = fs::read_to_string(path).expect("read corpus file");
    let doc = noema_dom::parse(&html);
    println!("=== SNAPSHOT (budget 2000 chars) ===");
    print!("{}", noema_snapshot::snapshot(&doc, url).render(2000));
    println!("\n=== MARKDOWN (cited) ===");
    print!("{}", noema_markdown::extract(&doc, url).render_cited());
    println!("\n=== TOOLS ===");
    println!("{}", noema_agent_proto::tool_catalogue_json());
}
