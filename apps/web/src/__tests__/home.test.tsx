import React from "react";
import { render, screen } from "@testing-library/react";
import HomePage from "../app/page";

describe("HomePage", () => {
  it("renders bootstrap title", () => {
    render(<HomePage />);
    expect(screen.getByText("Fast Scenario Detection")).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Visualization" })[0]).toHaveAttribute("href", "/visualization");
    expect(screen.getByRole("link", { name: "Processed Videos" })).toHaveAttribute(
      "href",
      "/review/session/56b93c7f-d84d-42e0-9aad-b44f97c8f793",
    );
  });
});
