import { render, screen } from "@testing-library/react";
import SearchPage from "../app/search/page";

describe("SearchPage", () => {
  it("renders search controls", () => {
    render(<SearchPage />);
    expect(screen.getByPlaceholderText("tailgating near pedestrians")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Search" })).toBeInTheDocument();
  });
});
